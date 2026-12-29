# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.models.hy_v4.common.dfly_speculator import DFLY_ALLOWED_KV_CONNECTORS


def test_dfly_allows_kv_offloading_with_the_dfly_speculator():
    """`OffloadingConnector` is a local connector, not PD disaggregation."""
    assert "OffloadingConnector" in DFLY_ALLOWED_KV_CONNECTORS


def test_dfly_allowed_connectors_are_exactly_the_supported_set():
    assert set(DFLY_ALLOWED_KV_CONNECTORS) == {
        "DecodeBenchConnector",
        "OffloadingConnector",
        "NixlConnector",
        "MooncakeConnector",
    }
