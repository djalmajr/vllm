# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.reasoning.muse_glimmer_reasoning_parser import (
    MuseGlimmerGrammarGate,
    MuseGlimmerReasoningParser,
)


class _FakeTokenizer:
    """Tokenizer boundary with one id per ATEM piece."""

    # Decoded text, not the vocabulary key: the token decodes to
    # "< |message|>" (no space), which is what _ANSWER_HEADER matches.
    _pieces = {1: "to=user", 2: "to=self", 7: "<|message|>"}

    def get_vocab(self):
        return {"<|message|>": 7}

    def decode(self, input_ids):
        return "".join(self._pieces.get(token_id, "") for token_id in input_ids)


def _gate():
    return MuseGlimmerGrammarGate(_FakeTokenizer())


def test_parser_names_the_grammar_gate_class():
    assert MuseGlimmerReasoningParser.grammar_gate_cls is MuseGlimmerGrammarGate


def test_gate_opens_only_on_the_user_channel():
    gate = _gate()
    assert gate.is_reasoning_end([1, 7]) is True
    assert gate.is_reasoning_end([2, 7]) is False
    assert gate.is_reasoning_end([1]) is False
    assert gate.is_reasoning_end([]) is False
    assert gate.is_reasoning_end_streaming([1, 7], [7]) is True
    assert gate.is_reasoning_end_streaming([2, 7], [7]) is False
