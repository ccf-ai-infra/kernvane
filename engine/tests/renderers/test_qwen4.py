# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
from dataclasses import dataclass, field
from typing import Any, get_args

import pytest
from transformers import PreTrainedTokenizerBase

from vllm.config.model import TokenizerMode
from vllm.exceptions import VLLMValidationError
from vllm.renderers import ChatParams
from vllm.renderers.qwen4 import Qwen4Renderer, _reorder_tool_results
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.hf import get_cached_tokenizer
from vllm.tokenizers.registry import TokenizerRegistry


class StubQwen4Tokenizer(PreTrainedTokenizerBase):
    """Minimal stand-in for Qwen4's native tiktoken-backed tokenizer."""

    def __init__(self, token_ids: list[int] | None = None, bos_id: int | None = None):
        self._vocab = {"a": 1, "b": 2, "<|im_start|>": 3}
        self._all_special_ids = [3]
        self._all_special_tokens = ["<|im_start|>"]
        self.token_ids = token_ids or [11, 12, 13]
        self.bos_id = bos_id
        self.truncation_side = "right"
        self.model_input_names = ["input_ids", "attention_mask"]
        self.calls: list[dict[str, Any]] = []
        self.conversations: list[list[dict[str, Any]]] = []
        self.fast_encode_calls: list[tuple[str, bool]] = []
        self.fallback_encode_calls: list[tuple[str, dict[str, Any]]] = []
        self.fallback_call_calls: list[tuple[Any, dict[str, Any]]] = []

    @property
    def is_fast(self) -> bool:
        return False

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def all_special_ids(self) -> list[int]:
        return list(self._all_special_ids)

    @property
    def all_special_tokens(self) -> list[str]:
        return list(self._all_special_tokens)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def __len__(self) -> int:
        return len(self._vocab)

    def _encode_text_piece(self, text: str, *, allow_special: bool) -> list[int]:
        self.fast_encode_calls.append((text, allow_special))
        return [ord(ch) for ch in text]

    def encode(self, text, *args, **kwargs):
        self.fallback_encode_calls.append((text, dict(kwargs)))
        return [999]

    def __call__(self, text=None, *args, **kwargs):
        self.fallback_call_calls.append((text, dict(kwargs)))
        return {"fallback": True, "text": text, "kwargs": kwargs}

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
        reasoning_effort: str | None = None,
        tokenize: bool = True,
    ) -> list[int]:
        self.conversations.append(conversation)
        self.calls.append(
            {
                "tools": tools,
                "add_generation_prompt": add_generation_prompt,
                "enable_thinking": enable_thinking,
                "reasoning_effort": reasoning_effort,
                "tokenize": tokenize,
            }
        )
        return list(self.token_ids)


class BaseOnlyTokenizer(PreTrainedTokenizerBase):
    """Tokenizer that inherits PreTrainedTokenizerBase.apply_chat_template."""

    pass


@dataclass
class MockHFConfig:
    model_type: str = "qwen4_moe"


@dataclass
class MockModelConfig:
    runner_type: str = "generate"
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    multimodal_config: Any = None
    hf_config: MockHFConfig = field(default_factory=MockHFConfig)
    allowed_local_media_path: str = ""
    allowed_media_domains: Any = None
    enable_prompt_embeds: bool = False
    renderer_num_workers: int = 1


@dataclass
class MockParallelConfig:
    _api_process_rank: int = 0


@dataclass
class MockVllmConfig:
    model_config: MockModelConfig
    parallel_config: MockParallelConfig


def _make_renderer(tokenizer: Any) -> Qwen4Renderer:
    config = MockVllmConfig(MockModelConfig(), MockParallelConfig())
    return Qwen4Renderer(config, tokenizer)  # type: ignore[arg-type]


def test_qwen4_registered():
    assert "qwen4" in get_args(TokenizerMode)
    assert RENDERER_REGISTRY.load_renderer_cls("qwen4") is Qwen4Renderer
    assert TokenizerRegistry.load_tokenizer_cls("qwen4").__name__ == "CachedHfTokenizer"


def test_reorder_tool_results_matches_tool_call_order():
    messages = [
        {"role": "user", "content": "run tools"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "a"}},
                {"id": "call_b", "type": "function", "function": {"name": "b"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_b", "content": "second"},
        {"role": "tool", "tool_call_id": "call_a", "content": "first"},
    ]
    reordered = _reorder_tool_results(messages)  # type: ignore[arg-type]
    assert [m.get("tool_call_id") for m in reordered[2:]] == ["call_a", "call_b"]


def test_reorder_tool_results_keeps_original_order_if_unresolved():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "a"}}
            ],
        },
        {"role": "tool", "tool_call_id": "unknown", "content": "x"},
        {"role": "tool", "tool_call_id": "call_a", "content": "a"},
    ]
    reordered = _reorder_tool_results(messages)  # type: ignore[arg-type]
    assert [m.get("tool_call_id") for m in reordered[1:]] == ["unknown", "call_a"]


def test_qwen4_renderer_translates_kwargs_and_preserves_tool_parts():
    tokenizer = get_cached_tokenizer(StubQwen4Tokenizer([101, 102, 103]))
    renderer = _make_renderer(tokenizer)
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "calc", "arguments": "{}"},
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "content": [
                {"type": "text", "text": "part1"},
                {"type": "text", "text": "part2"},
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "text", "text": "first"}],
        },
    ]
    tools = [{"type": "function", "function": {"name": "lookup"}}]
    params = ChatParams(
        chat_template_kwargs={
            "tools": tools,
            "thinking": False,
            "reasoning_effort": "none",
            "add_generation_prompt": True,
            "unsupported_kwarg": "ignored",
        }
    )

    conversation, prompt = renderer.render_messages(messages, params)  # type: ignore[arg-type]

    assert prompt == {"prompt_token_ids": [101, 102, 103]}
    # Tool results were reordered and kept as structured lists
    # (normalize_for_jinja=False).
    assert conversation[2]["tool_call_id"] == "call_1"
    assert isinstance(conversation[2]["content"], list)
    assert conversation[3]["tool_call_id"] == "call_2"
    assert isinstance(conversation[3]["content"], list)
    assert len(conversation[3]["content"]) == 2

    call = tokenizer.calls[-1]
    assert call["tools"] == tools
    assert call["enable_thinking"] is False
    assert call["reasoning_effort"] == "off"
    assert call["add_generation_prompt"] is True
    assert call["tokenize"] is True


def test_qwen4_renderer_async_matches_sync():
    tokenizer = get_cached_tokenizer(StubQwen4Tokenizer([7, 8, 9]))
    renderer = _make_renderer(tokenizer)
    messages = [{"role": "user", "content": "hello"}]
    params = ChatParams(chat_template_kwargs={"add_generation_prompt": True})

    conv_sync, prompt_sync = renderer.render_messages(messages, params)  # type: ignore[arg-type]
    conv_async, prompt_async = asyncio.run(
        renderer.render_messages_async(messages, params)  # type: ignore[arg-type]
    )

    assert conv_async == conv_sync
    assert prompt_async == prompt_sync == {"prompt_token_ids": [7, 8, 9]}


def test_qwen4_renderer_validation_errors():
    tokenizer = get_cached_tokenizer(StubQwen4Tokenizer())
    renderer = _make_renderer(tokenizer)
    messages = [{"role": "user", "content": "hello"}]

    with pytest.raises(VLLMValidationError, match="Jinja chat template"):
        renderer.render_messages(
            messages,  # type: ignore[arg-type]
            ChatParams(chat_template="{{ messages }}"),
        )

    with pytest.raises(VLLMValidationError, match="continuing a final message"):
        renderer.render_messages(
            messages,  # type: ignore[arg-type]
            ChatParams(chat_template_kwargs={"continue_final_message": True}),
        )

    base_renderer = _make_renderer(BaseOnlyTokenizer.__new__(BaseOnlyTokenizer))
    with pytest.raises(VLLMValidationError, match="requires native chat encoding"):
        base_renderer.render_messages(messages, ChatParams())  # type: ignore[arg-type]


def test_cached_tokenizer_qwen4_fast_encode_and_fallbacks():
    raw = StubQwen4Tokenizer()
    cached = get_cached_tokenizer(raw)

    # Simple encode with add_special_tokens uses fast _encode_text_piece.
    assert cached.encode("abc", add_special_tokens=False) == [97, 98, 99]
    assert cached.fast_encode_calls[-1] == ("abc", True)
    assert cached.fallback_encode_calls == []

    # allow_special_tokens=False and right-truncation stay on fast path.
    assert cached.encode(
        "abcd", allow_special_tokens=False, truncation=True, max_length=2
    ) == [97, 98]
    assert cached.fast_encode_calls[-1] == ("abcd", False)

    # __call__ matches HF BatchEncoding semantics (with and without attention_mask).
    enc_default = cached("ab", add_special_tokens=False)
    assert dict(enc_default) == {"input_ids": [97, 98], "attention_mask": [1, 1]}

    enc_no_mask = cached("ab", add_special_tokens=False, return_attention_mask=False)
    assert dict(enc_no_mask) == {"input_ids": [97, 98]}
    assert cached.fallback_call_calls == []

    # Complex kwargs (e.g., return_tensors, list input, or truncation without
    # explicit max_length) fall back to super().
    assert cached.encode("ab", return_tensors="pt") == [999]
    assert len(cached.fallback_encode_calls) == 1
    assert cached.encode("abcd", truncation=True) == [999]
    assert len(cached.fallback_encode_calls) == 2
    out = cached(["a", "b"])
    assert out["fallback"] is True
    out_trunc = cached("abcd", truncation=True)
    assert out_trunc["fallback"] is True

    # Tokenizer with bos_id != None must NOT take the fast path.
    with_bos = get_cached_tokenizer(StubQwen4Tokenizer(bos_id=1))
    assert with_bos.encode("abc", add_special_tokens=True) == [999]
    assert with_bos.fast_encode_calls == []
    assert len(with_bos.fallback_encode_calls) == 1
