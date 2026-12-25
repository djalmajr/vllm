# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compatibility entry point for the Muse Glimmer reasoning parser."""

from collections.abc import Iterable, Sequence

from vllm.reasoning.muse_reasoning_parser import MuseReasoningParser

_ANSWER_HEADER = "to=user<|message|>"
# Tokens decoded to recognise the header. It has 3 today; the slack covers
# another tokenization without decoding the whole context at every step.
_TAIL = 12


class MuseGlimmerReasoningParser(MuseReasoningParser):
    _glimmer_compat = True


class MuseGlimmerGrammarGate(MuseGlimmerReasoningParser):
    """Tells the structured-output manager where the answer to the user starts.

    The serving parser keeps `to=user` inside its reasoning phase because it
    surfaces that content itself, so the grammar never engaged. Tool channels
    are not constrained here: the grammar describes the answer, not the call.
    """

    def _opens_answer(self, input_ids: Sequence[int]) -> bool:
        message_id = self.vocab.get("<|message|>")
        n = len(input_ids)
        if n == 0 or input_ids[n - 1] != message_id:
            return False
        tail = [input_ids[i] for i in range(max(0, n - _TAIL), n)]
        return self.model_tokenizer.decode(tail).endswith(_ANSWER_HEADER)

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        return self._opens_answer(input_ids)

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        return self._opens_answer(input_ids)


MuseGlimmerReasoningParser.grammar_gate_cls = MuseGlimmerGrammarGate
