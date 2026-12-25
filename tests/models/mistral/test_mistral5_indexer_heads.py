# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

import vllm.utils.deep_gemm as deep_gemm
from vllm.models.mistral.mistral5.nvidia import indexer


@pytest.mark.parametrize(("num_heads", "padded"), [(24, 32), (48, 64), (64, 64)])
def test_indexer_heads_are_padded_with_deep_gemm_turned_off(
    monkeypatch, num_heads, padded
):
    monkeypatch.setenv("VLLM_USE_DEEP_GEMM", "0")
    platform = SimpleNamespace(is_cuda=lambda: True, support_deep_gemm=lambda: True)
    for module in (indexer, deep_gemm):
        monkeypatch.setattr(module, "current_platform", platform)
        monkeypatch.setattr(module, "has_deep_gemm", lambda: True, raising=False)
    assert indexer._padded_indexer_num_heads(num_heads) == padded
