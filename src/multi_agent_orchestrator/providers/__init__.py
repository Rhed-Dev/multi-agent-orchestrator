"""LLM provider adapters behind a common protocol."""

from __future__ import annotations

import os
from collections.abc import Mapping

from .anthropic import DEFAULT_ANTHROPIC_MODEL, AnthropicProvider
from .base import (
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
    LLMProvider,
    ProviderError,
    TokenUsage,
    ToolCallRequest,
    ToolSpec,
)
from .fake import FAKE_MODEL, FakeLLM, ScriptStep
from .openai import DEFAULT_OPENAI_MODEL, OpenAIProvider
from .pricing import PRICING, AgentCost, CostLedger, ModelPricing, cost_of

__all__ = [
    "FAKE_MODEL",
    "PRICING",
    "AgentCost",
    "AnthropicProvider",
    "ChatMessage",
    "CompletionRequest",
    "CompletionResponse",
    "CostLedger",
    "FakeLLM",
    "LLMProvider",
    "ModelPricing",
    "OpenAIProvider",
    "ProviderError",
    "ScriptStep",
    "TokenUsage",
    "ToolCallRequest",
    "ToolSpec",
    "cost_of",
    "provider_from_env",
]


def provider_from_env(env: Mapping[str, str] | None = None) -> LLMProvider | None:
    """Pick a real provider from environment keys, or None for offline mode.

    Precedence: OPENAI_API_KEY, then ANTHROPIC_API_KEY. Callers fall back to a
    scripted :class:`FakeLLM` when this returns None, which is what keeps the
    demo and the API runnable with no credentials at all.
    """
    source: Mapping[str, str] = env if env is not None else os.environ
    openai_key = source.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        return OpenAIProvider(
            api_key=openai_key,
            model=source.get("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL,
        )
    anthropic_key = source.get("ANTHROPIC_API_KEY", "").strip()
    if anthropic_key:
        return AnthropicProvider(
            api_key=anthropic_key,
            model=source.get("ANTHROPIC_MODEL", "").strip() or DEFAULT_ANTHROPIC_MODEL,
        )
    return None
