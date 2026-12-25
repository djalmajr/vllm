# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 with NVFP4 routed experts: precision of each layer and weight loading.

The kernels need an SM12x GPU, so only their selection is replaced here. The model, the
checkpoint loader and the quantization of the weights are the real ones, on the CPU.
"""

import json
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
import vllm.model_executor.layers.quantization.modelopt as modelopt
import vllm.model_executor.layers.quantization.online.fp8 as online_fp8
import vllm.models.mistral.mistral5.quant_config as mxfp4
from tests.kernels.moe.utils import make_dummy_moe_config
from tests.models.mistral.test_mistral5 import _mistral5_nano_params
from vllm.config import (
    DeviceConfig,
    LoadConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (
    FlashInferExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
from vllm.model_executor.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PtpcOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    ref_nvfp4_quant,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.models.mistral.mistral5.nvidia import nvfp4_routed_experts as nvfp4
from vllm.models.mistral.mistral5.nvidia.model import Mistral5ForCausalLM
from vllm.models.mistral.mistral5.nvidia.mtp import Mistral5MTPModel
from vllm.models.mistral.mistral5.quant_config import Mistral5QuantConfig
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.mistral import (
    adapt_config_dict,
    get_mistral5_mtp_config,
)
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
TINY_TRUNK = {
    "language_model.model.layers.0.self_attn.o_proj": 4.0,
    "language_model.model.layers.1.self_attn.qkv_proj": 4.0,
    "language_model.model.layers.2.mlp.routed_expert_down_proj": 4.0,
}


def _nvfp4_params(**overrides) -> dict:
    params = _mistral5_nano_params()
    params.pop("dtype")
    params["mtp"] = {
        "n_layers": 1,
        "depth": 3,
        "is_moe": True,
        "norm_strategy": "megatron",
        "shortcut_moe": True,
        "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128},
    }
    return {
        **params,
        "converted": {"PackNvfp4RoutedExperts": True},
        "quantization": {"routed_experts_qformat": "nvfp4"},
        **overrides,
    }


def _tiny_params() -> dict:
    """One GDP, one DSA and one MoE block with a few small experts."""
    params = _nvfp4_params(
        dim=512, hidden_dim=256, vocab_size=256, n_heads=2, head_dim=256
    )
    pattern = "M-*EME"
    params.update(n_layers=len(pattern), hybrid_layer_pattern=pattern)
    params["gdp"].update(n_qk_heads=2, n_v_heads=2)
    params["dsa"]["sharing"] = "off,off,full,off,off,off"
    params["moe"].update(
        num_experts=4,
        num_experts_per_tok=2,
        expert_hidden_dim=128,
        expert_latent_dim=64,
    )
    return params


@pytest.fixture
def cpu_platform(monkeypatch):
    platform = type(current_platform)
    monkeypatch.setattr(platform, "device_type", "cpu")
    monkeypatch.setattr(platform, "dist_backend", "gloo")
    monkeypatch.setattr(platform, "is_cuda", lambda self: False)
    monkeypatch.setattr(platform, "is_cpu", lambda self: True)


@pytest.fixture
def make_config(tmp_path, monkeypatch, cpu_platform, dist_init):
    init_workspace_manager(torch.device("cpu"))
    monkeypatch.setattr(
        modelopt,
        "select_nvfp4_moe_backend",
        lambda **_: (NvFp4MoeBackend.FLASHINFER_CUTLASS, FlashInferExperts),
    )

    class _NoKernel:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def process_weights_after_loading(self, layer) -> None:
            pass

        def input_quant_key(self) -> None:
            return None

    monkeypatch.setattr(online_fp8, "init_fp8_linear_kernel", _NoKernel)
    monkeypatch.setattr(nvfp4, "FlashInferCutlassNvFp4LinearKernel", _NoKernel)

    def make(params: dict) -> VllmConfig:
        (tmp_path / "params.json").write_text(json.dumps(params))
        # Spares the retries of the Transformers config parser.
        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": "mistral", "max_position_embeddings": 4096})
        )
        config = VllmConfig(
            model_config=ModelConfig(
                model=str(tmp_path),
                config_format="mistral",
                tokenizer_mode="mistral",
                skip_tokenizer_init=True,
                dtype="bfloat16",
                max_model_len=4096,
            ),
            device_config=DeviceConfig("cpu"),
            load_config=LoadConfig(load_format="dummy"),
        )
        quant_config = config.model_config.hf_config.quantization_config
        config.quant_config = get_quantization_config(
            quant_config["quant_method"]
        ).from_config(quant_config)
        return config

    yield make
    reset_workspace_manager()


def _build(config: VllmConfig, device: str) -> Mistral5ForCausalLM:
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device(device),
    ):
        return Mistral5ForCausalLM(vllm_config=config, prefix="language_model")


def _precisions(model: torch.nn.Module) -> dict[str, str]:
    kinds = {
        nvfp4.Mistral5Nvfp4Linear: "nvfp4",
        Fp8PtpcOnlineLinearMethod: "fp8",
        UnquantizedLinearMethod: "bf16",
    }
    return {
        name: kinds[type(module.quant_method)]
        for name, module in model.named_modules()
        if isinstance(module, LinearBase)
    }


def _dequantize_nvfp4(packed, scales, global_scale) -> torch.Tensor:
    """Decode the checkpoint layout: low nibble first, a scale per 16 values."""
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2).long()
    values = E2M1[codes & 7] * torch.where(codes & 8 > 0, -1.0, 1.0)
    return values * scales.float().repeat_interleave(16, dim=-1) * global_scale


def _quantize_expert(weight: torch.Tensor) -> dict[str, torch.Tensor]:
    global_scale = weight.abs().max() / (6 * 448)
    values, scales = ref_nvfp4_quant(weight, 1 / global_scale, 16)
    codes = (values.abs()[..., None] == E2M1).int().argmax(-1) + 8 * (values < 0)
    codes = codes.to(torch.uint8)
    return {
        "weight": codes[:, 0::2] | (codes[:, 1::2] << 4),
        "weight_scale": scales.to(torch.float8_e4m3fn),
        "weight_scale_2": global_scale.reshape(1),
    }


# Where a consolidated layer keeps each tensor: the pattern puts block 0 at sublayers
# 0 and 1, block 1 at 2 and 3, block 2 at 4 and 5.
def _raw_name(name: str) -> str:
    """Inverse of `map_mistral5_weight_name` for the tiny pattern."""
    top = {
        "model.embed_tokens.weight": "tok_embeddings.weight",
        "model.norm.weight": "norm.weight",
        "lm_head.weight": "output.weight",
        "model.wide_residual_readout.read_logit": "wide_residual_readout.read_logit",
    }
    if name in top:
        return top[name]
    _, _, block, rest = name.split(".", 3)
    mixer, ffn = f"layers.{2 * int(block)}.", f"layers.{2 * int(block) + 1}."
    for branch, sublayer in (("attention", mixer), ("ffn", ffn)):
        if rest.startswith(f"{branch}_wide_residual."):
            leaf = rest.rsplit(".", 1)[1]
            part = {
                "read_logit": "reader",
                "write_logit": "writer",
                "retention_logit": "writer.discount",
            }[leaf]
            return f"{sublayer}{branch}_connection.{part}.{leaf}"
    if rest.startswith("mlp.shortcut_wide_residual."):
        return ffn + "shortcut_moe_reader.read_logit"
    if rest.startswith("mlp.shortcut_norm."):
        return ffn + "shortcut_moe_pre_norm.weight"
    if rest.startswith("input_layernorm."):
        return mixer + "attention_norm.weight"
    if rest.startswith("post_attention_layernorm."):
        return ffn + "ffn_norm.weight"
    if rest in ("self_attn.A_log", "self_attn.dt_bias"):
        return mixer + rest.replace("self_attn.", "attention.decay.")
    if rest.startswith("self_attn."):
        rest = rest.replace("o_proj", "wo").removeprefix("self_attn.")
        return f"{mixer}attention.{rest}"
    if rest in ("mlp.w1.weight", "mlp.w2.weight"):
        return ffn + rest.replace("mlp.", "ffn.ffn.")
    return ffn + rest.removeprefix("mlp.")


def _checkpoint(model) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """A random checkpoint of `model`, and the BF16 value of its quantized weights."""
    generator = torch.Generator().manual_seed(0)

    def random(*shape: int) -> torch.Tensor:
        # Uneven rows and columns, so that a misplaced block or scale shows.
        values = torch.randn(*shape, generator=generator)
        return (values * torch.linspace(0.1, 3, shape[0])[:, None]).bfloat16()

    tensors: dict[str, torch.Tensor] = {}
    originals: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        parent, dot, leaf = name.rpartition(".")
        if isinstance(module, RoutedExperts):
            config = module.moe_config
            shape = (config.intermediate_size, config.hidden_dim)
            for expert in range(config.num_logical_experts):
                for key in ("w1", "w2"):
                    path = f"{name.removesuffix('.routed_experts')}.{expert}.{key}"
                    weight = random(*(shape if key == "w1" else shape[::-1])).float()
                    originals[path] = weight
                    for tensor, value in _quantize_expert(weight).items():
                        tensors[f"{path}.{tensor}"] = value
        elif isinstance(module, LinearBase):
            shards = model.packed_modules_mapping.get(leaf, [leaf])
            sizes = getattr(module, "output_sizes", None) or [module.weight.shape[0]]
            weight = random(sum(sizes), module.weight.shape[1])
            originals[name] = weight
            for shard, value in zip(shards, weight.split(sizes), strict=True):
                tensors[f"{parent}{dot}{shard}.weight"] = value.contiguous()
                tensors[f"{parent}{dot}{shard}.qscale_weight"] = torch.ones(1, 1)
        else:
            for key, param in module.named_parameters(recurse=False):
                tensors[f"{name}.{key}"] = torch.ones(param.shape)
    originals["lm_head"] = tensors["lm_head.weight"] = random(256, 512)
    return {_raw_name(name): tensor for name, tensor in tensors.items()}, originals


@pytest.fixture
def tiny(make_config, tmp_path, monkeypatch):
    path = tmp_path / "trunk.json"
    path.write_text(json.dumps(TINY_TRUNK))
    monkeypatch.setattr(nvfp4, "TRUNK_MODULES_PATH", path)
    config = make_config(_tiny_params())
    model = _build(config, "cpu")
    with set_current_vllm_config(config), set_default_torch_dtype(torch.bfloat16):
        yield model, *_checkpoint(model)


def test_config_accepts_only_packed_nvfp4_experts():
    def quant_config(**overrides):
        return adapt_config_dict(
            _nvfp4_params(**overrides), defaults={}
        ).quantization_config

    assert quant_config() == {"quant_method": "mistral5_nvfp4"}
    assert quant_config(converted={"PackMxfp4RoutedExperts": True}) == {
        "quant_method": "mistral5",
        "mxfp8_linears": True,
    }
    for refused in (
        {"converted": None},
        {"quantization": {"routed_experts_qformat": "fp8"}},
    ):
        with pytest.raises(ValueError, match="packed MXFP4"):
            quant_config(**refused)


@pytest.mark.parametrize("name", ["ML5_TRUNK", "ML5_FP8_HEAD"])
def test_unknown_option_value_is_an_error(monkeypatch, name):
    monkeypatch.setenv(name, "int8")
    with pytest.raises(ValueError, match=name):
        nvfp4.Mistral5Nvfp4Config()


@pytest.mark.parametrize(
    ("trunk", "linears"),
    [
        ("nvfp4", {"nvfp4": 152, "fp8": 56, "bf16": 100}),
        ("fp8", {"fp8": 208, "bf16": 100}),
        ("bf16", {"bf16": 308}),
    ],
)
def test_nano_precisions(make_config, monkeypatch, trunk, linears):
    """The trunk map matches the module names of the whole Nano, where the layers the
    model computes in BF16 by itself stay in BF16."""
    monkeypatch.setenv("ML5_TRUNK", trunk)
    params = _nvfp4_params()
    params["moe"].update(num_experts=16)
    config = make_config(params)
    model = _build(config, "meta")
    precisions = _precisions(model)
    assert Counter(precisions.values()) == linears
    assert {
        name.rsplit(".", 1)[1]
        for name, kind in precisions.items()
        if kind == "bf16" and trunk != "bf16"
    } <= {"w_decay_beta", "conv1d", "wk_weights_proj", "gate"}
    model.quant_config.check_trunk_modules()
    assert isinstance(model.lm_head.quant_method, nvfp4.Mistral5Fp8Head)

    vision = "vision_encoder.transformer.layers.0.attention.o_proj"
    method = model.quant_config.get_quant_method(model.model.layers[0].mlp.w1, vision)
    assert type(method) is UnquantizedLinearMethod


def test_drafter_precisions(make_config):
    config = make_config(_nvfp4_params())
    draft = get_mistral5_mtp_config(config.model_config.hf_text_config)
    config.model_config.hf_text_config = draft
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("meta"),
    ):
        model = Mistral5MTPModel(
            vllm_config=config, config=draft, layer_offset=40, prefix="model"
        )
    assert Counter(_precisions(model).values()) == {"fp8": 8, "bf16": 2}
    (experts,) = (m for m in model.modules() if isinstance(m, RoutedExperts))
    assert isinstance(experts.quant_method, nvfp4.Mistral5ModelOptNvFp4FusedMoE)


def test_mxfp4_checkpoints_keep_their_unquantized_linears(make_config, monkeypatch):
    requested = []
    # The MXFP4 experts have no kernel here, and any other method will do.
    experts = nvfp4.Mistral5Nvfp4Config().expert_config
    monkeypatch.setattr(
        mxfp4,
        "Mxfp4MoEMethod",
        lambda config: modelopt.ModelOptNvFp4FusedMoE(experts, config),
    )
    monkeypatch.setattr(
        mxfp4,
        "build_linear_method",
        lambda _config, _format, prefix: (
            requested.append(prefix.rsplit(".", 1)[1]) or UnquantizedLinearMethod()
        ),
    )
    params = {**_tiny_params(), "converted": {"PackMxfp4RoutedExperts": True}}
    model = _build(make_config(params), "meta")
    assert type(model.quant_config) is Mistral5QuantConfig
    # One dense and two shared feed-forwards, and a single DSA block.
    assert Counter(requested) == {
        "w1": 3,
        "w2": 3,
        "qkv_proj": 1,
        "o_proj": 1,
        "wq_b": 1,
    }


def test_loaded_weights_reconstruct_the_checkpoint(tiny):
    model, tensors, originals = tiny
    model.load_weights(tensors.items())

    kinds = Counter()
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if isinstance(module, RoutedExperts):
            for expert in range(4):
                for key, param in (("w1", "w13"), ("w2", "w2")):
                    path = f"{name.removesuffix('.routed_experts')}.{expert}.{key}"
                    restored = _dequantize_nvfp4(
                        getattr(module, f"{param}_weight")[expert],
                        getattr(module, f"{param}_weight_scale")[expert],
                        getattr(module, f"{param}_weight_scale_2")[expert],
                    )
                    kinds["expert"] += 1
                    _assert_reconstructed(restored, originals[path], 0.15)
        elif isinstance(method, nvfp4.Mistral5Nvfp4Linear):
            weight_scale = module.alpha * module.input_global_scale_inv
            restored = _dequantize_nvfp4(
                module.weight, module.weight_scale, weight_scale
            )
            kinds["nvfp4"] += 1
            _assert_reconstructed(restored, originals[name], 0.15)
        elif isinstance(method, Fp8PtpcOnlineLinearMethod):
            restored = module.weight.float().t() * module.weight_scale.float()
            kinds["head" if name == "lm_head" else "fp8"] += 1
            _assert_reconstructed(restored, originals[name], 0.04)
        elif isinstance(module, LinearBase):
            kinds["bf16"] += 1
            assert torch.equal(module.weight, originals[name])
    assert kinds == {"expert": 16, "nvfp4": 3, "fp8": 14, "bf16": 7, "head": 1}


def _assert_reconstructed(restored, original, tolerance: float) -> None:
    # Per row, as the rows differ in magnitude.
    original = original.float()
    error = (restored - original).norm(dim=1) / original.norm(dim=1)
    assert error.max() < tolerance


def test_nvfp4_linear_scales_undo_the_activation_quantization(tiny):
    """The kernel multiplies the quantized operands and then applies `alpha`."""
    model, tensors, originals = tiny
    model.load_weights(tensors.items())
    name = "model.layers.2.mlp.routed_expert_down_proj"
    layer = model.get_submodule(name)
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(32, 512, generator=generator, dtype=torch.float32).clamp(-4, 4)
    values, scales = ref_nvfp4_quant(x, layer.input_global_scale_inv, 16)
    x_quantized = values * scales.float().repeat_interleave(16, dim=1)
    weight = _dequantize_nvfp4(layer.weight, layer.weight_scale, 1.0)
    output = x_quantized @ weight.t() * layer.alpha
    expected = F.linear(x, originals[name].float())
    assert (output - expected).norm() / expected.norm() < 0.15


def test_experts_run_with_an_activation_scale_of_one(tiny, monkeypatch):
    model, tensors, _ = tiny
    model.load_weights(tensors.items())
    layer = next(m for m in model.modules() if isinstance(m, RoutedExperts))

    class _Converting(Exception):
        pass

    def convert(*, a13_scale, a2_scale, **_):
        raise _Converting(a13_scale.unique().tolist(), a2_scale.unique().tolist())

    monkeypatch.setattr(modelopt, "convert_to_nvfp4_moe_kernel_format", convert)
    with pytest.raises(_Converting) as scales:
        layer.quant_method.process_weights_after_loading(layer)
    assert scales.value.args == ([1.0], [1.0])


def test_trunk_module_the_model_lacks_is_an_error(tiny):
    model, tensors, _ = tiny
    model.quant_config.unmatched_modules.add("language_model.model.layers.0.typo")
    with pytest.raises(ValueError, match="layers.0.typo"):
        model.load_weights(tensors.items())


def test_misnamed_trunk_module_is_reported(make_config, tmp_path, monkeypatch):
    path = tmp_path / "trunk.json"
    path.write_text(json.dumps({"model.layers.0.self_attn.o_proj": 4.0}))
    monkeypatch.setattr(nvfp4, "TRUNK_MODULES_PATH", path)
    model = _build(make_config(_tiny_params()), "meta")
    with pytest.raises(ValueError, match="trunk.json names modules"):
        model.load_weights([])


@pytest.mark.parametrize(
    "name",
    [
        "layers.0.attention.wo_gate.weight",
        "layers.3.experts.2.w1.weight_scale_2",
        "layers.4.attention.decay.A_log",
        "output.weight",
    ],
)
def test_missing_weight_is_an_error(tiny, name):
    model, tensors, _ = tiny
    del tensors[name]
    with pytest.raises(ValueError, match="1 Mistral5 weights are not in"):
        model.load_weights(tensors.items())


def test_unexpected_weight_is_an_error(tiny):
    model, tensors, _ = tiny
    tensors["layers.3.experts.4.w1.weight"] = tensors["layers.3.experts.3.w1.weight"]
    with pytest.raises(ValueError, match="Unexpected or repeated"):
        model.load_weights(tensors.items())


def test_only_the_fp8_head_computes_under_another_head_dtype(tiny, monkeypatch):
    model, tensors, originals = tiny
    model.load_weights(tensors.items())
    head = model.lm_head
    head.quant_method.fp8_linear.apply_weights = lambda layer, x, _bias: F.linear(
        x, (layer.weight.float().t() * layer.weight_scale.float()).to(x.dtype)
    )
    processor = LogitsProcessor(256)
    assert processor.head_dtype == torch.float32
    hidden = torch.randn(8, 512, dtype=torch.bfloat16)
    logits = processor._apply_head(head, hidden, None)
    assert logits.dtype == torch.float32
    expected = F.linear(hidden.float(), originals["lm_head"].float())
    assert (logits - expected).norm() / expected.norm() < 0.05

    head.quant_method = Fp8PtpcOnlineLinearMethod()
    with pytest.raises(ValueError, match="only supported for an unquantized lm_head"):
        processor._apply_head(head, hidden, None)


@pytest.mark.parametrize(
    ("family", "keys", "refused"),
    [
        (120, (kNvfp4Static, kNvfp4Dynamic), False),
        (100, (kNvfp4Static, kNvfp4Dynamic), True),
        (120, (None, None), True),
    ],
)
def test_unfused_clamped_relu2_needs_sm12x_nvfp4(
    monkeypatch, cpu_platform, family, keys, refused
):
    monkeypatch.setattr(
        type(current_platform),
        "is_device_capability_family",
        lambda self, capability, *_: capability == family,
    )

    def reason(activation: MoEActivation) -> str:
        config = make_dummy_moe_config(activation=activation)
        return str(
            FlashInferExperts.is_supported_config(
                FlashInferExperts, config, *keys, mk.FusedMoEActivationFormat.Standard
            )[1]
        )

    assert ("clamped" in reason(MoEActivation.CLAMPED_RELU2_NO_MUL)) is refused
    assert "clamped" not in reason(MoEActivation.RELU2_NO_MUL)


def test_flashinfer_patch_is_all_or_nothing(tmp_path):
    script = Path(__file__).parents[3] / "appliance/patch-flashinfer.py"
    edits = runpy.run_path(str(script))["EDITS"]
    (tmp_path / "_build_meta.py").write_text('__version__ = "0.7.7"\n')
    for name, pairs in edits.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("\n".join(before for before, _ in pairs))

    def run() -> int:
        return subprocess.run([sys.executable, script, tmp_path]).returncode

    def sources() -> dict[str, str]:
        return {name: (tmp_path / name).read_text() for name in edits}

    original = sources()
    *_, last = edits
    (tmp_path / last).write_text("changed upstream")
    broken = sources()
    assert run() != 0 and sources() == broken
    (tmp_path / last).write_text(original[last])
    (tmp_path / "_build_meta.py").write_text('__version__ = "0.7.8"\n')
    assert run() != 0 and sources() == original
    (tmp_path / "_build_meta.py").write_text('__version__ = "0.7.7"\n')
    assert run() == 0
    patched = sources()
    assert patched["jit/fused_moe.py"].count("fused_moe_120_clamped_relu2") == 1
    assert run() != 0 and sources() == patched
