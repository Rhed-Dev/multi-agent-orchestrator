"""Provider-neutral chat-completion contract.

Every model backend — OpenAI, Anthropic, or the deterministic FakeLLM — sits
behind the same :class:`LLMProvider` protocol. The orchestrator core only ever
sees :class:`CompletionRequest` / :class:`CompletionResponse`, which keeps
patterns, tracing, and cost accounting completely independent of any vendor
wire format.
"""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field


class ProviderError(Exception):
    """A model backend failed to produce a completion."""


class TokenUsage(BaseModel):
    """Input/output token counts for one completion."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class ToolCallRequest(BaseModel):
    """The model asking the runtime to execute a tool."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    """One turn of conversation, including tool-call plumbing.

    ``tool_calls`` is set on assistant turns that requested tools;
    ``tool_call_id``/``tool_name`` are set on ``role="tool"`` result turns.
    Provider adapters map these onto each vendor's wire format.
    """

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None


class ToolSpec(BaseModel):
    """A JSON-schema'd tool definition advertised to the model."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    parameters: dict[str, Any]


class CompletionRequest(BaseModel):
    """Everything a provider needs to produce one completion."""

    model_config = ConfigDict(extra="forbid")

    model: str
    system: str = ""
    messages: list[ChatMessage]
    tools: list[ToolSpec] = Field(default_factory=list)
    max_tokens: int = 1024
    metadata: dict[str, str] = Field(default_factory=dict)


class CompletionResponse(BaseModel):
    """A provider's answer: text, optional tool calls, and usage."""

    model_config = ConfigDict(extra="forbid")

    text: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str = ""


class LLMProvider(Protocol):
    """Anything that can turn a CompletionRequest into a CompletionResponse."""

    @property
    def name(self) -> str:
        """Short backend identifier (``openai``, ``anthropic``, ``fake``)."""
        ...

    @property
    def default_model(self) -> str:
        """Model used when an agent does not pin one explicitly."""
        ...

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        """Produce one completion. Raises ProviderError on backend failure."""
        ...
