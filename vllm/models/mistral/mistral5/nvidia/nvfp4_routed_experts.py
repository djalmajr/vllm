# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 sojufx
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 checkpoints with NVFP4 routed experts on SM12x.

The checkpoint stores the experts in NVFP4 and every other weight in BF16. The trunk
linears are quantized while loading: to NVFP4 where `nvfp4_trunk_modules.json` has the
module's largest input activation, to FP8 elsewhere.
"""

import json
import os
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch import nn

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
    FlashInferCutlassNvFp4LinearKernel,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
)
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PtpcOnlineLinearMethod,
    OnlineLinearBase,
    _is_tp_sharded,
)
from vllm.model_executor.layers.quantization.online.nvfp4 import (
    FLOAT8_E4M3_MAX,
    _quantize_nvfp4,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    FLOAT4_E2M1_MAX,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    amax_for_tp_weight_quant,
    weight_amax,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.utils import replace_parameter

logger = init_logger(__name__)

TRUNK_MODULES_PATH = Path(__file__).with_name("nvfp4_trunk_modules.json")


def _env_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    value = os.getenv(name, default)
    if value not in choices:
        raise ValueError(f"{name}={value!r} is not one of {', '.join(choices)}")
    return value


class Mistral5Nvfp4Linear(OnlineLinearBase):
    """NVFP4 weights quantized while loading, and NVFP4 activations scaled by their
    calibrated maximum."""

    def __init__(self, activation_amax: float) -> None:
        super().__init__()
        self.activation_amax = activation_amax
        self.kernel = FlashInferCutlassNvFp4LinearKernel(NvFp4LinearLayerConfig())

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        weight = self.get_weight_for_quantization(layer)
        amax = amax_for_tp_weight_quant(
            weight_amax(weight).float().reshape(1), _is_tp_sharded(layer)
        )
        packed, scales, weight_scale = _quantize_nvfp4(weight, amax)
        input_scale = torch.tensor(
            self.activation_amax / (FLOAT4_E2M1_MAX * FLOAT8_E4M3_MAX),
            dtype=torch.float32,
            device=weight.device,
        )
        replace_parameter(layer, "weight", packed)
        replace_parameter(layer, "weight_scale", scales)
        replace_parameter(layer, "input_global_scale_inv", input_scale.reciprocal())
        replace_parameter(layer, "alpha", input_scale * weight_scale)
        self.kernel.process_weights_after_loading(layer)
        self.release_requantization_source_weights(layer)
        layer._already_called_process_weights_after_loading = True

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.kernel.apply_weights(layer, x, bias)


# The expert weight loader recognizes ModelOpt NVFP4 tensors by "ModelOpt" in the name.
class Mistral5ModelOptNvFp4FusedMoE(ModelOptNvFp4FusedMoE):
    """NVFP4 experts from a checkpoint without activation scales: they are 1."""

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        layer.w13_input_scale.data.fill_(1.0)
        layer.w2_input_scale.data.fill_(1.0)
        super().process_weights_after_loading(layer)


class Mistral5Fp8Head(Fp8PtpcOnlineLinearMethod):
    def apply_with_output_dtype(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        bias: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        logits = self.apply(layer, hidden_states).to(dtype)
        return logits if bias is None else logits + bias.to(dtype)


class Mistral5Nvfp4Config(QuantizationConfig):
    """NVFP4 routed experts, with the other linears quantized while loading.

    `ML5_TRUNK` sets the target's linears: `nvfp4` (NVFP4 for the modules in
    `nvfp4_trunk_modules.json`, FP8 for the others), `fp8` or `bf16`. The MTP
    drafter's are always FP8. `ML5_FP8_HEAD=0` keeps the output head in BF16.
    """

    def __init__(self) -> None:
        super().__init__()
        self.trunk = _env_choice("ML5_TRUNK", "nvfp4", ("nvfp4", "fp8", "bf16"))
        self.fp8_head = _env_choice("ML5_FP8_HEAD", "1", ("0", "1")) == "1"
        self.nvfp4_modules: dict[str, float] = (
            json.loads(TRUNK_MODULES_PATH.read_text()) if self.trunk == "nvfp4" else {}
        )
        self.unmatched_modules = set(self.nvfp4_modules)
        self.expert_config = ModelOptNvFp4Config(
            quant_method="NVFP4", is_checkpoint_nvfp4_serialized=True
        )

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "mistral5_nvfp4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 120

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Mistral5Nvfp4Config":
        return cls()

    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            return Mistral5ModelOptNvFp4FusedMoE(self.expert_config, layer.moe_config)
        if isinstance(layer, ParallelLMHead):
            return Mistral5Fp8Head() if self.fp8_head else None
        if not isinstance(layer, LinearBase):
            return None
        if prefix in self.nvfp4_modules:
            self.unmatched_modules.discard(prefix)
            return Mistral5Nvfp4Linear(self.nvfp4_modules[prefix])
        is_target = prefix.startswith("language_model.model.")
        is_drafter = prefix.startswith("model.")
        if is_drafter or (is_target and self.trunk != "bf16"):
            return Fp8PtpcOnlineLinearMethod()
        return UnquantizedLinearMethod()

    def check_trunk_modules(self) -> None:
        if self.unmatched_modules:
            raise ValueError(
                f"{TRUNK_MODULES_PATH.name} names modules the model does not quantize: "
                f"{sorted(self.unmatched_modules)[:8]}"
            )

    def prepare_weights(
        self,
        root: nn.Module,
        packed_modules_mapping: dict[str, list[str]],
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Drop the MXFP8 scales of the BF16 weights, and require every other tensor
        to be one the model expects, exactly once."""
        missing = _checkpoint_names(root, packed_modules_mapping)
        for name, tensor in weights:
            if name.endswith(".qscale_weight"):
                continue
            if name not in missing:
                raise ValueError(f"Unexpected or repeated Mistral5 weight: {name}")
            missing.remove(name)
            yield name, tensor
        if missing:
            raise ValueError(
                f"{len(missing)} Mistral5 weights are not in the checkpoint: "
                f"{sorted(missing)[:8]}"
            )
        _log_precisions(root)


def linear_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """The config for linears that only NVFP4-expert checkpoints quantize."""
    return quant_config if isinstance(quant_config, Mistral5Nvfp4Config) else None


def _checkpoint_names(
    root: nn.Module, packed_modules_mapping: dict[str, list[str]]
) -> set[str]:
    names: set[str] = set()
    for name, module in root.named_modules():
        parent, dot, leaf = name.rpartition(".")
        if isinstance(module, RoutedExperts):
            experts = name.removesuffix(".routed_experts")
            names.update(
                f"{experts}.{expert}.{weight}.{tensor}"
                for expert in range(module.moe_config.num_logical_experts)
                for weight in ("w1", "w2")
                for tensor in ("weight", "weight_scale", "weight_scale_2")
            )
        elif isinstance(module, LinearBase):
            shards = packed_modules_mapping.get(leaf, [leaf])
            names.update(f"{parent}{dot}{shard}.weight" for shard in shards)
        else:
            names.update(
                f"{name}.{param}" if name else param
                for param, _ in module.named_parameters(recurse=False)
            )
    # A drafter gets these modules from the target.
    if not getattr(root, "has_own_embed_tokens", True):
        names.discard("model.embed_tokens.weight")
    if not getattr(root, "has_own_lm_head", True):
        names.discard("lm_head.weight")
    return names


def _log_precisions(root: nn.Module) -> None:
    linears: Counter[str] = Counter()
    expert_layers = 0
    for module in root.modules():
        if isinstance(module, RoutedExperts):
            expert_layers += 1
        elif isinstance(module, LinearBase):
            method = module.quant_method
            linears[
                "NVFP4"
                if isinstance(method, Mistral5Nvfp4Linear)
                else "FP8"
                if isinstance(method, Fp8PtpcOnlineLinearMethod)
                else "BF16"
            ] += 1
    logger.info(
        "%s: linears in NVFP4: %d, FP8: %d, BF16: %d; NVFP4 expert layers: %d; "
        "FP8 output head: %s",
        type(root).__name__,
        linears["NVFP4"],
        linears["FP8"],
        linears["BF16"],
        expert_layers,
        isinstance(
            getattr(getattr(root, "lm_head", None), "quant_method", None),
            Mistral5Fp8Head,
        ),
    )
