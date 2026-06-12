"""Anthropic Messages API adapter.

Same shape as the OpenAI adapter: pure ``build_payload`` / ``parse_response``
functions (unit-testable offline) around a single ``httpx`` POST. The notable
mapping differences from OpenAI's wire format:

* the system prompt is a top-level ``system`` field, not a message;
* assistant tool calls are ``tool_use`` content blocks;
* tool results travel back as ``tool_result`` blocks inside a *user* message.
"""

from __future__ import annotations

from typing import Any

import httpx

from .base import (
    CompletionRequest,
    CompletionResponse,
    ProviderError,
    TokenUsage,
    ToolCallRequest,
)

ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-6"


def build_payload(request: CompletionRequest) -> dict[str, Any]:
    """Map a CompletionRequest onto the Messages API wire format."""
    messages: list[dict[str, Any]] = []
    for message in request.messages:
        if message.role == "assistant" and message.tool_calls:
            blocks: list[dict[str, Any]] = []
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            blocks.extend(
                {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": call.arguments,
                }
                for call in message.tool_calls
            )
            messages.append({"role": "assistant", "content": blocks})
        elif message.role == "tool":
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": message.tool_call_id or "",
                            "content": message.content,
                        }
                    ],
                }
            )
        else:
            messages.append({"role": message.role, "content": message.content})

    payload: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "messages": messages,
    }
    if request.system:
        payload["system"] = request.system
    if request.tools:
        payload["tools"] = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in request.tools
        ]
    return payload


def parse_response(data: dict[str, Any]) -> CompletionResponse:
    """Map a Messages API response body back onto CompletionResponse."""
    blocks = data.get("content")
    if not isinstance(blocks, list):
        raise ProviderError("malformed Anthropic response: missing content blocks")
    text = "".join(block.get("text", "") for block in blocks if block.get("type") == "text")
    tool_calls = [
        ToolCallRequest(
            id=block["id"],
            name=block["name"],
            arguments=block.get("input") or {},
        )
        for block in blocks
        if block.get("type") == "tool_use"
    ]
    usage = data.get("usage") or {}
    return CompletionResponse(
        text=text,
        tool_calls=tool_calls,
        usage=TokenUsage(
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
        ),
        model=str(data.get("model", "")),
    )


class AnthropicProvider:
    """LLMProvider backed by the Anthropic Messages endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        base_url: str = ANTHROPIC_BASE_URL,
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=timeout)

    @property
    def name(self) -> str:
        return "anthropic"

    @property
    def default_model(self) -> str:
        return self._model

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        payload = build_payload(request)
        try:
            response = await self._client.post(
                f"{self._base_url}/messages",
                json=payload,
                headers={
                    "x-api-key": self._api_key,
                    "anthropic-version": ANTHROPIC_VERSION,
                },
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Anthropic request failed: {exc}") from exc
        return parse_response(response.json())

    async def aclose(self) -> None:
        await self._client.aclose()
