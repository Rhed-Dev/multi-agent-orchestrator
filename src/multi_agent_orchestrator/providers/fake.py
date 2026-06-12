"""Deterministic, scriptable LLM for tests and the offline demo.

The hard problem with testing multi-agent systems is that real models are
stochastic. FakeLLM removes the randomness without removing the *shape* of the
interaction: it returns scripted :class:`ScriptStep`\\ s per agent (text, tool
calls, injected delays, injected failures), so tests can assert exact
orchestration behaviour — retry counts, timeout failover, message ordering —
against a fully reproducible model.

Routing: the orchestrator stamps ``metadata["agent"]`` on each request, and
the script is keyed by agent name (``"*"`` is a wildcard queue). When a queue
is exhausted the fake falls back to a deterministic synthesized reply, so
unscripted calls never fail.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from .base import (
    CompletionRequest,
    CompletionResponse,
    ProviderError,
    TokenUsage,
    ToolCallRequest,
)

FAKE_MODEL = "fake-turbo"


class ScriptStep(BaseModel):
    """One scripted completion: text and/or tool calls, plus failure knobs."""

    model_config = ConfigDict(extra="forbid")

    text: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    delay_s: float = 0.0
    error: str = ""  # non-empty -> raise ProviderError(error) instead of answering


def _estimate_tokens(text: str) -> int:
    """Deterministic stand-in for a tokenizer: ~4 chars per token, min 1."""
    return max(1, len(text) // 4)


class FakeLLM:
    """Scriptable provider implementing the LLMProvider protocol."""

    def __init__(
        self,
        script: Mapping[str, Sequence[ScriptStep]] | None = None,
        model: str = FAKE_MODEL,
    ) -> None:
        self._script: dict[str, list[ScriptStep]] = {
            key: list(steps) for key, steps in (script or {}).items()
        }
        self._model = model
        self._call_counts: dict[str, int] = {}

    @property
    def name(self) -> str:
        return "fake"

    @property
    def default_model(self) -> str:
        return self._model

    def calls_for(self, agent: str) -> int:
        """How many completions this agent has requested (test helper)."""
        return self._call_counts.get(agent, 0)

    def _next_step(self, agent: str, request: CompletionRequest) -> ScriptStep:
        queue = self._script.get(agent)
        if queue:
            return queue.pop(0)
        wildcard = self._script.get("*")
        if wildcard:
            return wildcard.pop(0)
        # Deterministic fallback: echo the latest user content.
        last_user = next(
            (m.content for m in reversed(request.messages) if m.role == "user"), ""
        )
        turn = self._call_counts[agent]  # already incremented by complete()
        return ScriptStep(text=f"[{agent or 'fake'} r{turn}] {last_user[:160]}")

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        agent = request.metadata.get("agent", "*")
        self._call_counts[agent] = self._call_counts.get(agent, 0) + 1
        step = self._next_step(agent, request)
        if step.delay_s > 0:
            await asyncio.sleep(step.delay_s)
        if step.error:
            raise ProviderError(step.error)
        input_text = request.system + "".join(m.content for m in request.messages)
        usage = TokenUsage(
            input_tokens=_estimate_tokens(input_text),
            output_tokens=_estimate_tokens(step.text) + 8 * len(step.tool_calls),
        )
        return CompletionResponse(
            text=step.text,
            tool_calls=list(step.tool_calls),
            usage=usage,
            model=request.model or self._model,
        )
