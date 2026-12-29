# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep selected weights in pinned host memory instead of device memory.

An embedding table is read over PCIe through an accelerator view of a
pinned CPU tensor. Vision blocks are copied to the device right before
they run and released right after, through a forward wrapper or module
hooks. The host tensors are stored on the model, so they stay alive for
as long as the model does; a second load reuses them instead of copying
again. Every entry point is guarded by its own environment variable, and
with the variables off nothing here runs.
"""

from collections.abc import Callable, Iterable
from typing import Literal

import torch
from torch import nn

ViewFactory = Callable[[torch.Tensor], torch.Tensor]
HostFactory = Callable[[torch.Size, torch.dtype], torch.Tensor]


def _pinned_host(shape: torch.Size, dtype: torch.dtype) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, pin_memory=True)


def _accelerator_view(cpu_tensor: torch.Tensor) -> torch.Tensor:
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    return get_accelerator_view_from_cpu_tensor(cpu_tensor)


def _empty_cache() -> None:
    torch.accelerator.empty_cache()


def _enabled(env_var: str) -> bool:
    import os

    return os.getenv(env_var) == "1"


def _entries(
    model: nn.Module,
) -> list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor]]:
    return model.__dict__.setdefault("_host_memory", [])


def _wrapped_blocks(model: nn.Module) -> set[int]:
    return model.__dict__.setdefault("_host_memory_wrapped", set())


def _to_host(
    model: nn.Module,
    param: torch.nn.Parameter,
    make_view: ViewFactory,
    make_host: HostFactory,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if any(entry_param is param for entry_param, _, _ in _entries(model)):
        return None
    host = make_host(param.shape, param.dtype)
    host.copy_(param.data)
    view = make_view(host)
    param.data = view
    _entries(model).append((param, host, view))
    return host, view


def embedding_params(model: nn.Module) -> list[torch.nn.Parameter]:
    """Input embedding tables of `model`, excluding any output head."""
    return [
        param
        for name, param in model.named_parameters()
        if name.endswith("embed_tokens.weight")
    ]


def child_blocks(module: nn.Module) -> list[nn.Module]:
    """Direct children of `module`, expanding `ModuleList` children."""
    return [
        block
        for child in module.children()
        for block in (child if isinstance(child, nn.ModuleList) else [child])
    ]


def keep_embedding_on_host(
    model: nn.Module,
    env_var: str,
    params: Iterable[torch.nn.Parameter | None],
    *,
    loaded_names: Iterable[str] | None = None,
    make_view: ViewFactory = _accelerator_view,
    make_host: HostFactory = _pinned_host,
    empty_cache: Callable[[], None] = _empty_cache,
) -> None:
    """Move `params` to pinned host memory when `env_var` is `"1"`.

    When `loaded_names` is given, nothing moves unless one of its names
    ends in `embed_tokens.weight`: a load that never delivered the
    embedding must not pin an unloaded table.
    """
    if not _enabled(env_var):
        return
    if loaded_names is not None and not any(
        name.endswith("embed_tokens.weight") for name in loaded_names
    ):
        return
    converted = False
    for param in params:
        if param is None:
            continue
        entry = _to_host(model, param, make_view, make_host)
        if entry is not None:
            host, _view = entry
            print(
                f"{env_var}: {host.numel() * host.element_size() / 2**30:.2f} "
                "GiB na memoria do servidor",
                flush=True,
            )
            converted = True
    if converted:
        empty_cache()


def keep_vision_blocks_on_host(
    model: nn.Module,
    env_var: str,
    blocks: Iterable[nn.Module | None],
    *,
    strategy: Literal["forward", "hooks"] = "forward",
    make_view: ViewFactory = _accelerator_view,
    make_host: HostFactory = _pinned_host,
    empty_cache: Callable[[], None] = _empty_cache,
) -> None:
    """Move every parameter of `blocks` to pinned host memory.

    Each block is copied to the device right before it runs and released
    right after: by wrapping `block.forward`, or by module hooks when
    `strategy` is `"hooks"`.
    """
    if not _enabled(env_var):
        return
    size = 0
    count = 0
    for block in blocks:
        if block is None or id(block) in _wrapped_blocks(model):
            continue
        entries: list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor]] = []
        for param in block.parameters():
            entry = _to_host(model, param, make_view, make_host)
            if entry is not None:
                entries.append((param, *entry))
                size += entry[0].numel() * entry[0].element_size()
        if not entries:
            continue
        _wrapped_blocks(model).add(id(block))
        count += 1
        if strategy == "hooks":

            def load(_module, _args, _kwargs, _entries=entries) -> None:
                for param, host, view in _entries:
                    param.data = host.to(view.device, non_blocking=True)

            def release(_module, _args, _kwargs, _output, _entries=entries) -> None:
                for param, _host, view in _entries:
                    param.data = view

            block.register_forward_pre_hook(load, with_kwargs=True)
            block.register_forward_hook(release, with_kwargs=True)
        else:

            def forward(
                *args, _run=block.forward, _entries=entries, **kwargs
            ) -> object:
                # vLLM's compile decorator calls ``forward`` directly and
                # skips module hooks, so the copy wraps ``forward`` itself.
                for param, host, view in _entries:
                    param.data = host.to(view.device, non_blocking=True)
                try:
                    return _run(*args, **kwargs)
                finally:
                    for param, _host, view in _entries:
                        param.data = view

            block.forward = forward  # type: ignore[method-assign]
    if count:
        print(
            f"{env_var}: {size / 2**30:.2f} GiB na memoria do servidor, {count} blocos",
            flush=True,
        )
        empty_cache()
