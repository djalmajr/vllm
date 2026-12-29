# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from torch import nn

from vllm.models.common import host_memory


class _ViewFactory:
    """CPU stand-in for the accelerator view: a distinct tensor, same values."""

    def __init__(self) -> None:
        self.calls = 0
        self.hosts: list[torch.Tensor] = []

    def __call__(self, host: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        self.hosts.append(host)
        return host.clone()


class _EmbeddingHolder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Parameter(torch.ones(2, 3))
        self.other = nn.Parameter(torch.ones(1))


class _VisionBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2, 2))
        self.seen_data: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_data = self.weight.data
        return x + self.weight.data


def _no_cache() -> None:
    return None


def _plain_host(shape, dtype):
    """CPU allocation without pin_memory, which needs a CUDA driver."""
    return torch.empty(shape, dtype=dtype)


@pytest.fixture
def view_factory() -> _ViewFactory:
    return _ViewFactory()


def test_embedding_moves_only_when_enabled(monkeypatch, view_factory):
    model = _EmbeddingHolder()
    original = model.embed_tokens.data
    monkeypatch.setenv("TEST_EMBED_HOST", "1")
    host_memory.keep_embedding_on_host(
        model,
        "TEST_EMBED_HOST",
        [model.embed_tokens],
        make_view=view_factory,
        make_host=_plain_host,
        empty_cache=_no_cache,
    )
    assert view_factory.calls == 1
    assert model.embed_tokens.data is not original
    assert torch.equal(model.embed_tokens.data, torch.ones(2, 3))
    # The pinned host tensor stays referenced by the model.
    assert any(host is view_factory.hosts[0] for _, host, _ in model._host_memory)


def test_embedding_stays_put_when_disabled(monkeypatch, view_factory):
    model = _EmbeddingHolder()
    monkeypatch.delenv("TEST_EMBED_HOST", raising=False)
    host_memory.keep_embedding_on_host(
        model,
        "TEST_EMBED_HOST",
        [model.embed_tokens],
        make_view=view_factory,
        make_host=_plain_host,
        empty_cache=_no_cache,
    )
    assert view_factory.calls == 0
    assert not hasattr(model, "_host_memory")


def test_embedding_requires_a_loaded_embedding_name(monkeypatch, view_factory):
    model = _EmbeddingHolder()
    monkeypatch.setenv("TEST_EMBED_HOST", "1")
    host_memory.keep_embedding_on_host(
        model,
        "TEST_EMBED_HOST",
        [model.embed_tokens],
        loaded_names={"model.layers.0.weight"},
        make_view=view_factory,
        make_host=_plain_host,
        empty_cache=_no_cache,
    )
    assert view_factory.calls == 0
    host_memory.keep_embedding_on_host(
        model,
        "TEST_EMBED_HOST",
        [model.embed_tokens],
        loaded_names={"model.embed_tokens.weight"},
        make_view=view_factory,
        make_host=_plain_host,
        empty_cache=_no_cache,
    )
    assert view_factory.calls == 1


def test_embedding_second_load_does_not_copy_again(monkeypatch, view_factory):
    model = _EmbeddingHolder()
    monkeypatch.setenv("TEST_EMBED_HOST", "1")
    kwargs = {
        "make_view": view_factory,
        "make_host": _plain_host,
        "empty_cache": _no_cache,
    }
    host_memory.keep_embedding_on_host(
        model, "TEST_EMBED_HOST", [model.embed_tokens], **kwargs
    )
    original = model.embed_tokens.data
    host_memory.keep_embedding_on_host(
        model, "TEST_EMBED_HOST", [model.embed_tokens], **kwargs
    )
    assert view_factory.calls == 1
    assert model.embed_tokens.data is not original
    assert torch.equal(model.embed_tokens.data, torch.ones(2, 3))


def test_embedding_params_excludes_the_output_head():
    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(4, 3)
            self.lm_head = nn.Linear(3, 4, bias=False)

    params = host_memory.embedding_params(_Model())
    assert [param.shape for param in params] == [torch.Size([4, 3])]


def test_vision_forward_wrapper_swaps_and_restores(monkeypatch, view_factory):
    model = nn.Module()
    block = _VisionBlock()
    monkeypatch.setenv("TEST_VISION_HOST", "1")
    host_memory.keep_vision_blocks_on_host(
        model,
        "TEST_VISION_HOST",
        [block],
        make_view=view_factory,
        make_host=_plain_host,
        empty_cache=_no_cache,
    )
    assert view_factory.calls == 1
    assert torch.equal(block(torch.ones(2)), torch.ones(2, 2) * 2)
    # Inside the block the parameter points at the host copy.
    assert torch.equal(block.seen_data, torch.ones(2, 2))
    # After the block it is back on the view, not the host copy.
    assert block.weight.data is not block.seen_data
    assert torch.equal(block.weight.data, torch.ones(2, 2))
    # A second load wraps nothing again.
    host_memory.keep_vision_blocks_on_host(
        model,
        "TEST_VISION_HOST",
        [block],
        make_view=view_factory,
        make_host=_plain_host,
        empty_cache=_no_cache,
    )
    assert view_factory.calls == 1


def test_vision_hooks_strategy_swaps_and_restores(monkeypatch, view_factory):
    model = nn.Module()
    block = _VisionBlock()
    monkeypatch.setenv("TEST_VISION_HOST", "1")
    host_memory.keep_vision_blocks_on_host(
        model,
        "TEST_VISION_HOST",
        [block],
        strategy="hooks",
        make_view=view_factory,
        make_host=_plain_host,
        empty_cache=_no_cache,
    )
    block(torch.ones(2))
    assert torch.equal(block.seen_data, torch.ones(2, 2))
    assert block.weight.data is not block.seen_data
    assert torch.equal(block.weight.data, torch.ones(2, 2))


def test_vision_skips_missing_blocks_when_disabled(monkeypatch, view_factory):
    model = nn.Module()
    block = _VisionBlock()
    monkeypatch.delenv("TEST_VISION_HOST", raising=False)
    host_memory.keep_vision_blocks_on_host(
        model,
        "TEST_VISION_HOST",
        [None, block],
        make_view=view_factory,
        make_host=_plain_host,
        empty_cache=_no_cache,
    )
    assert view_factory.calls == 0
    assert block.weight.data.shape == torch.Size([2, 2])


class _VisionTower(nn.Module):
    """Same shape as the real towers: layers in a list, then one more block."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_VisionBlock(), _VisionBlock()])
        self.merger = _VisionBlock()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.merger(x)


class _RecordingHost(torch.Tensor):
    """Host tensor that records the device copies asked of it."""

    copies: list[tuple[torch.device, bool]] = []

    def to(self, device, non_blocking=False):
        type(self).copies.append((device, non_blocking))
        return self.as_subclass(torch.Tensor).clone()


def test_child_blocks_expands_module_lists():
    tower = _VisionTower()
    blocks = host_memory.child_blocks(tower)
    assert [id(block) for block in blocks] == [
        id(tower.layers[0]),
        id(tower.layers[1]),
        id(tower.merger),
    ]


@pytest.mark.parametrize("strategy", ["forward", "hooks"])
def test_vision_tower_copies_every_block_to_the_view_device(
    monkeypatch, capsys, strategy
):
    tower = _VisionTower()
    monkeypatch.setenv("TEST_VISION_HOST", "1")
    monkeypatch.setattr(_RecordingHost, "copies", [])
    host_memory.keep_vision_blocks_on_host(
        nn.Module(),
        "TEST_VISION_HOST",
        host_memory.child_blocks(tower),
        strategy=strategy,
        make_view=lambda host: host.as_subclass(torch.Tensor).clone(),
        make_host=lambda shape, dtype: _plain_host(shape, dtype).as_subclass(
            _RecordingHost
        ),
        empty_cache=_no_cache,
    )
    assert "3 blocos" in capsys.readouterr().out
    assert _RecordingHost.copies == []
    assert torch.equal(tower(torch.zeros(2, 2)), torch.full((2, 2), 3.0))
    # One copy per block, asked for the device of the view.
    assert _RecordingHost.copies == [(torch.device("cpu"), True)] * 3
