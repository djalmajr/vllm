# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest
from mistral_common.protocol.instruct.validator import ValidationMode
from transformers.tokenization_mistral_common import MistralCommonBackend

from vllm.tokenizers.mistral import MistralTokenizer, _to_mistral_common_parts

_PIXEL = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4"
    "nGNgYGD4DwABBAEAX+XDSwAAAABJRU5ErkJggg=="
)
_CHAT_IMAGE = {"type": "image_url", "image_url": {"url": _PIXEL}}
_INPUT_IMAGE = {"type": "input_image", "image_url": _PIXEL, "detail": "auto"}
_CALL = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "abcdefghi",
            "type": "function",
            "function": {"name": "view_image", "arguments": "{}"},
        }
    ],
}


def _conversation(text_type, image, tool_content):
    return [
        {"role": "user", "content": [{"type": text_type, "text": "Look"}, image]},
        _CALL,
        {"role": "tool", "tool_call_id": "abcdefghi", "content": tool_content},
    ]


_CHAT = _conversation(
    "text", _CHAT_IMAGE, [{"type": "text", "text": "done"}, _CHAT_IMAGE]
)
_RESPONSES = _conversation(
    "input_text", _INPUT_IMAGE, [{"type": "input_text", "text": "done"}, _INPUT_IMAGE]
)


def test_responses_parts_match_chat_parts():
    assert _to_mistral_common_parts(_RESPONSES) == _CHAT


def test_other_content_is_untouched():
    messages = [
        {"role": "system", "content": "plain"},
        {"role": "user", "content": [{"type": "text", "text": "Hi"}, _CHAT_IMAGE]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "Hey"}]},
        {"role": "user", "content": [{"type": "input_image", "file_id": "f"}]},
    ]
    converted = _to_mistral_common_parts(messages)
    assert converted[:2] == messages[:2]
    assert converted[2]["content"] == [{"type": "text", "text": "Hey"}]
    assert converted[3] == messages[3]


def test_responses_conversation_renders_like_chat():
    path = os.environ.get(
        "MISTRAL_TOKENIZER_PATH", "mistralai/Mistral-Small-4-119B-2603"
    )
    try:
        backend = MistralCommonBackend.from_pretrained(path, mode=ValidationMode.test)
    except Exception:
        pytest.skip("tokenizer unavailable")
    tokenizer = MistralTokenizer(backend)
    expected = tokenizer.apply_chat_template(_CHAT, add_generation_prompt=True)
    rendered = tokenizer.apply_chat_template(_RESPONSES, add_generation_prompt=True)
    assert rendered == expected
