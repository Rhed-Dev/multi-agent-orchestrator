"""OpenAI chat-completions adapter.

A deliberately thin translation layer over the HTTP API: payload construction
and response parsing are pure module-level functions so they can be unit
tested offline, and the network call itself is a single ``httpx`` POST. No
vendor SDK — the whole point of the LLMProvider protocol is that backends are
swappable wire adapters, not framework dependencies.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from .base import (
    CompletionRequest,
    CompletionResponse,
    ProviderError,
    TokenUsage,
    ToolCallRequest,
)

OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def build_payload(request: CompletionRequest) -> dict[str, Any]:
    """Map a CompletionRequest onto the chat-completions wire format."""
    messages: list[dict[str, Any]] = []
    if request.system:
        messages.append({"role": "system", "content": request.system})
    for message in request.messages:
        if message.role == "assistant" and message.tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments),
                            },
                        }
                        for call in message.tool_calls
                    ],
                }
            )
        elif message.role == "tool":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": message.tool_call_id or "",
                    "content": message.content,
                }
            )
        else:
            messages.append({"role": message.role, "content": message.content})

    payload: dict[str, Any] = {
        "model": request.model,
        "messages": messages,
        "max_tokens": request.max_tokens,
    }
    if request.tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in request.tools
        ]
    return payload


def parse_response(data: dict[str, Any]) -> CompletionResponse:
    """Map a chat-completions response body back onto CompletionResponse."""
    try:
        choice = data["choices"][0]["message"]
    except (KeyError, IndexError) as exc:
        raise ProviderError(f"malformed OpenAI response: {exc!r}") from exc
    tool_calls = [
        ToolCallRequest(
            id=call["id"],
            name=call["function"]["name"],
            arguments=json.loads(call["function"]["arguments"] or "{}"),
        )
        for call in choice.get("tool_calls") or []
    ]
    usage = data.get("usage") or {}
    return CompletionResponse(
        text=choice.get("content") or "",
        tool_calls=tool_calls,
        usage=TokenUsage(
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
        ),
        model=str(data.get("model", "")),
    )


class OpenAIProvider:
    """LLMProvider backed by the OpenAI chat-completions endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_OPENAI_MODEL,
        base_url: str = OPENAI_BASE_URL,
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=timeout)

    @property
    def name(self) -> str:
        return "openai"

    @property
    def default_model(self) -> str:
        return self._model

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        payload = build_payload(request)
        try:
            response = await self._client.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"OpenAI request failed: {exc}") from exc
        return parse_response(response.json())

    async def aclose(self) -> None:
        await self._client.aclose()
