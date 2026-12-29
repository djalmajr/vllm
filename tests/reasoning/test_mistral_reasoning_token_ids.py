# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import reasoning


class _FakeTokenizer:
    """Tokenizer boundary: encoding splits control tokens into pieces."""

    all_special_tokens = ["[THINK]", "[END]"]

    def __init__(self) -> None:
        self.pieces = {
            "[THINK]": [11, 12, 13],
            "[END]": [21, 22],
            "<think>": [31],
            "think": [41],
        }
        self.special_ids = {"[THINK]": 101, "[END]": 202}

    def encode(self, marker, add_special_tokens=False):
        return list(self.pieces[marker])

    def convert_tokens_to_ids(self, token):
        return self.special_ids.get(token, 0)


class _FakeHuggingFaceTokenizer(_FakeTokenizer):
    all_special_tokens = ["[THINK]"]


@pytest.fixture
def mistral_tokenizer(monkeypatch):
    monkeypatch.setattr(
        reasoning,
        "is_mistral_tokenizer",
        lambda tokenizer: (
            isinstance(tokenizer, _FakeTokenizer)
            and not isinstance(tokenizer, _FakeHuggingFaceTokenizer)
        ),
    )
    return _FakeTokenizer()


def test_mistral_special_marker_resolves_to_its_single_id(mistral_tokenizer):
    assert reasoning._resolve_token_ids(mistral_tokenizer, "[THINK]") == [101]
    assert reasoning._resolve_token_ids(mistral_tokenizer, "[END]") == [202]


def test_mistral_plain_marker_is_encoded_not_looked_up(mistral_tokenizer):
    # "think" is an ordinary vocabulary piece: its encoding, not a single
    # vocabulary lookup, is what the reasoning budget must match.
    assert reasoning._resolve_token_ids(mistral_tokenizer, "think") == [41]
    assert reasoning._resolve_token_ids(mistral_tokenizer, "<think>") == [31]


def test_non_mistral_tokenizer_always_encodes(monkeypatch):
    monkeypatch.setattr(reasoning, "is_mistral_tokenizer", lambda tokenizer: False)
    tokenizer = _FakeHuggingFaceTokenizer()
    assert reasoning._resolve_token_ids(tokenizer, "[THINK]") == [11, 12, 13]
