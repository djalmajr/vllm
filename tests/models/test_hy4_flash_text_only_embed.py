# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch
from torch import nn

from vllm.config import LoadConfig
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.common import host_memory
from vllm.models.hy_v4_flash.common import model as flash_model


class _TinyInner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(4, 3)
        self.loaded_parts: set[str] = set()

    def verify_loaded_parts(self) -> None:
        return None


@dataclass(frozen=True)
class _TinyConfig:
    num_hidden_layers: int = 0
    num_nextn_predict_layers: int = 0
    engram_layer_ids: tuple[int, ...] = ()


class _TinyFlash(flash_model.HYV4FlashForCausalLMMixin):
    """The mixin alone, with the smallest inner model that loads."""

    def __init__(self) -> None:
        super().__init__()
        self.config = _TinyConfig()
        self.model = _TinyInner()
        self.hf_to_vllm_mapper = WeightsMapper()
        self._load_config = LoadConfig()
        self._weight_loading_depth = 0
        self._seen_weights: set[str] = set()
        self._loaded_weights: set[str] = set()


class _ViewFactory:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, host: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return host.clone()


def _plain_host(shape, dtype):
    return torch.empty(shape, dtype=dtype)


def test_text_only_load_moves_embedding_when_hy4_embed_host(monkeypatch):
    view_factory = _ViewFactory()

    def recording_keep(model, env_var, params, **kwargs):
        # The fix: load_weights passes the `loaded` set captured inside the
        # session, instead of reading `_loaded_weights` after it was cleared.
        assert kwargs["loaded_names"] == {"model.embed_tokens.weight"}
        return host_memory.keep_embedding_on_host(
            model,
            env_var,
            params,
            make_view=view_factory,
            make_host=_plain_host,
            empty_cache=lambda: None,
            **kwargs,
        )

    monkeypatch.setenv("HY4_EMBED_HOST", "1")
    monkeypatch.setattr(flash_model, "keep_embedding_on_host", recording_keep)
    flash = _TinyFlash()
    loaded = flash.load_weights(
        [("model.embed_tokens.weight", torch.full((4, 3), 2.0))]
    )
    assert loaded == {"model.embed_tokens.weight"}
    assert view_factory.calls == 1
    assert torch.equal(flash.model.embed_tokens.weight.data, torch.full((4, 3), 2.0))
    assert flash.__dict__["_host_memory"]


def test_text_only_load_leaves_embedding_when_hy4_embed_host_off(monkeypatch):
    monkeypatch.delenv("HY4_EMBED_HOST", raising=False)
    flash = _TinyFlash()
    loaded = flash.load_weights(
        [("model.embed_tokens.weight", torch.full((4, 3), 2.0))]
    )
    assert loaded == {"model.embed_tokens.weight"}
    assert torch.equal(flash.model.embed_tokens.weight.data, torch.full((4, 3), 2.0))
    assert "_host_memory" not in flash.__dict__
