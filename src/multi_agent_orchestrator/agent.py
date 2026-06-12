"""The Agent: role + system prompt + granted tools + scratchpad memory.

An agent is the unit that talks to a model. ``respond`` runs the standard
tool loop — complete, execute any requested tool calls, feed results back,
repeat — while recording an ``agent`` span with nested ``llm`` and ``tool``
spans and charging every completion to the cost ledger.

Tool access is allowlisted per agent: a tool call for anything outside the
agent's granted ``tools`` list is rejected even if the registry knows it.
"""

from __future__ import annotations

from collections.abc import Sequence

from .providers.base import (
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
    LLMProvider,
    ToolCallRequest,
)
from .providers.pricing import CostLedger
from .tools.registry import ToolError, ToolNotFoundError, ToolRegistry
from .tracing.recorder import TraceRecorder


class AgentError(Exception):
    """The agent could not produce a response (e.g. runaway tool loop)."""


class Agent:
    """A named, role-scoped LLM actor with tool access and scratchpad memory."""

    def __init__(
        self,
        *,
        name: str,
        role: str,
        system_prompt: str,
        provider: LLMProvider,
        recorder: TraceRecorder,
        ledger: CostLedger,
        model: str | None = None,
        registry: ToolRegistry | None = None,
        tools: Sequence[str] = (),
        max_tool_rounds: int = 4,
        max_tokens: int = 1024,
    ) -> None:
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.scratchpad: list[str] = []
        self._provider = provider
        self._recorder = recorder
        self._ledger = ledger
        self._model = model or provider.default_model
        self._registry = registry
        self._tools = list(tools)
        if self._tools and self._registry is None:
            raise ValueError(f"agent {name!r} grants tools but has no registry")
        self._max_tool_rounds = max_tool_rounds
        self._max_tokens = max_tokens

    def remember(self, note: str) -> None:
        """Append a note to this agent's scratchpad."""
        self.scratchpad.append(note)

    async def respond(self, prompt: str) -> str:
        """Run the completion/tool loop for one prompt and return final text."""
        with self._recorder.span("agent", self.name, role=self.role) as span:
            messages: list[ChatMessage] = [ChatMessage(role="user", content=prompt)]
            for _round in range(self._max_tool_rounds + 1):
                response = await self._complete(messages)
                if not response.tool_calls:
                    span.attrs["output_chars"] = len(response.text)
                    return response.text
                messages.append(
                    ChatMessage(
                        role="assistant",
                        content=response.text,
                        tool_calls=response.tool_calls,
                    )
                )
                for call in response.tool_calls:
                    try:
                        result = await self._run_tool(call)
                    except ToolError as exc:
                        # Surface the failure to the model; it can adapt or bail.
                        result = f"tool error: {exc}"
                    messages.append(
                        ChatMessage(
                            role="tool",
                            content=result,
                            tool_call_id=call.id,
                            tool_name=call.name,
                        )
                    )
            raise AgentError(
                f"agent {self.name!r} exceeded {self._max_tool_rounds} tool rounds"
            )

    async def _complete(self, messages: list[ChatMessage]) -> CompletionResponse:
        specs = (
            self._registry.specs(self._tools)
            if self._registry is not None and self._tools
            else []
        )
        request = CompletionRequest(
            model=self._model,
            system=self.system_prompt,
            messages=messages,
            tools=specs,
            max_tokens=self._max_tokens,
            metadata={"agent": self.name},
        )
        with self._recorder.span("llm", self._model, provider=self._provider.name) as span:
            response = await self._provider.complete(request)
            cost = self._ledger.record(
                self.name, response.model or self._model, response.usage
            )
            span.attrs.update(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                cost_usd=str(cost),
                tool_calls=len(response.tool_calls),
            )
        return response

    async def _run_tool(self, call: ToolCallRequest) -> str:
        with self._recorder.span("tool", call.name, arguments=call.arguments) as span:
            if call.name not in self._tools or self._registry is None:
                raise ToolNotFoundError(
                    f"agent {self.name!r} has no access to tool {call.name!r}"
                )
            result = await self._registry.call(call.name, call.arguments)
            span.attrs["result_chars"] = len(result)
            return result
