# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest
from mistral_common.exceptions import MistralCommonException
from mistral_common.protocol.instruct.validator import ValidationMode
from transformers.tokenization_mistral_common import MistralCommonBackend

from vllm.tokenizers.mistral import MistralTokenizer

_LONG = "mcp__a_server_with_a_rather_long_name__a_tool_that_adds_two_integer_numbers"


@pytest.fixture(scope="module")
def tokenizer():
    path = os.environ.get(
        "MISTRAL_TOKENIZER_PATH", "mistralai/Mistral-Small-4-119B-2603"
    )
    try:
        backend = MistralCommonBackend.from_pretrained(path, mode=ValidationMode.test)
    except Exception:
        pytest.skip("tokenizer unavailable")
    return MistralTokenizer(backend)


def _render(tokenizer, tool, called=None, answered=None, parameters=None):
    parameters = parameters or {"type": "object", "properties": {}}
    messages = [{"role": "user", "content": "Add 2 and 3"}]
    if called is not None:
        call = {
            "id": "abcdefghi",
            "type": "function",
            "function": {"name": called, "arguments": "{}"},
        }
        answer = {"role": "tool", "tool_call_id": "abcdefghi", "content": "5"}
        if answered is not None:
            answer["name"] = answered
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [call]},
            answer,
        ]
    tools = [
        {
            "type": "function",
            "function": {"name": tool, "description": "Add", "parameters": parameters},
        }
    ]
    ids = tokenizer.apply_chat_template(
        messages, tools=tools, add_generation_prompt=True
    )
    return tokenizer.decode(ids)


@pytest.mark.parametrize(
    "name", ["a" * 64, "a" * 65, _LONG, "mcp__Server-01__Tool-" + "Z9" * 30]
)
def test_name_reaches_the_prompt_whole(tokenizer, name):
    assert _render(tokenizer, name).count(name) == 1
    assert _render(tokenizer, name, called=name).count(name) == 2
    assert _render(tokenizer, name, called=name, answered=name).count(name) >= 2


@pytest.mark.parametrize(
    "name", ["", "with space", "dotted.name", _LONG + ".x", _LONG + "\n"]
)
def test_invalid_names_are_still_refused(tokenizer, name):
    with pytest.raises((MistralCommonException, ValueError)):
        _render(tokenizer, name)
    with pytest.raises((MistralCommonException, ValueError)):
        _render(tokenizer, "add", called=name)


def test_schema_of_a_long_named_tool_is_still_checked(tokenizer):
    with pytest.raises((MistralCommonException, ValueError)):
        _render(tokenizer, _LONG, parameters={"type": 5})
