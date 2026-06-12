"""FakeLLM determinism, cost accounting math, and adapter payload mapping."""

from __future__ import annotations

from decimal import Decimal

import pytest

from multi_agent_orchestrator.providers import (
    CostLedger,
    FakeLLM,
    ProviderError,
    ScriptStep,
    TokenUsage,
    cost_of,
)
from multi_agent_orchestrator.providers.anthropic import (
    build_payload as anthropic_payload,
)
from multi_agent_orchestrator.providers.anthropic import (
    parse_response as anthropic_parse,
)
from multi_agent_orchestrator.providers.base import (
    ChatMessage,
    CompletionRequest,
    ToolCallRequest,
    ToolSpec,
)
from multi_agent_orchestrator.providers.openai import build_payload as openai_payload
from multi_agent_orchestrator.providers.openai import parse_response as openai_parse


def _request(agent: str = "tester") -> CompletionRequest:
    return CompletionRequest(
        model="fake-turbo",
        system="be brief",
        messages=[ChatMessage(role="user", content="hello world")],
        metadata={"agent": agent},
    )


async def test_fake_llm_follows_script_per_agent() -> None:
    provider = FakeLLM(
        script={
            "tester": [ScriptStep(text="first"), ScriptStep(text="second")],
            "other": [ScriptStep(text="not yours")],
        }
    )
    assert (await provider.complete(_request())).text == "first"
    assert (await provider.complete(_request())).text == "second"
    assert provider.calls_for("tester") == 2


async def test_fake_llm_fallback_is_deterministic() -> None:
    first = await FakeLLM().complete(_request())
    second = await FakeLLM().complete(_request())
    assert first.text == second.text
    assert first.usage == second.usage
    assert first.usage.input_tokens > 0 and first.usage.output_tokens > 0


async def test_fake_llm_error_step_raises() -> None:
    provider = FakeLLM(script={"tester": [ScriptStep(error="model on fire")]})
    with pytest.raises(ProviderError, match="model on fire"):
        await provider.complete(_request())


def test_cost_of_known_model_is_exact() -> None:
    usage = TokenUsage(input_tokens=1000, output_tokens=500)
    # fake-turbo: $1/MTok in, $2/MTok out -> 0.001 + 0.001 exactly.
    assert cost_of("fake-turbo", usage) == Decimal("0.002")


def test_cost_of_unknown_model_is_zero() -> None:
    assert cost_of("mystery-9000", TokenUsage(input_tokens=10_000, output_tokens=10_000)) == 0


def test_ledger_accumulates_per_agent() -> None:
    ledger = CostLedger()
    ledger.record("planner", "fake-turbo", TokenUsage(input_tokens=1000, output_tokens=500))
    ledger.record("planner", "fake-turbo", TokenUsage(input_tokens=1000, output_tokens=500))
    ledger.record("writer", "fake-turbo", TokenUsage(input_tokens=2000, output_tokens=1000))

    by_agent = ledger.by_agent()
    assert by_agent["planner"].calls == 2
    assert by_agent["planner"].cost == Decimal("0.004")
    assert by_agent["writer"].usage.input_tokens == 2000
    assert ledger.total_cost == Decimal("0.008")
    assert ledger.total_usage.input_tokens == 4000
    assert ledger.total_usage.output_tokens == 2000


def _tool_loop_request() -> CompletionRequest:
    """A request mid tool loop: assistant asked for a tool, result came back."""
    call = ToolCallRequest(id="call-1", name="calculator", arguments={"expression": "1+1"})
    return CompletionRequest(
        model="some-model",
        system="sys",
        messages=[
            ChatMessage(role="user", content="add"),
            ChatMessage(role="assistant", content="", tool_calls=[call]),
            ChatMessage(role="tool", content="2", tool_call_id="call-1", tool_name="calculator"),
        ],
        tools=[
            ToolSpec(
                name="calculator",
                description="adds",
                parameters={"type": "object", "properties": {}},
            )
        ],
    )


def test_openai_payload_maps_tool_loop() -> None:
    payload = openai_payload(_tool_loop_request())
    roles = [message["role"] for message in payload["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assistant = payload["messages"][2]
    assert assistant["tool_calls"][0]["function"]["name"] == "calculator"
    tool_message = payload["messages"][3]
    assert tool_message["tool_call_id"] == "call-1"
    assert payload["tools"][0]["function"]["name"] == "calculator"


def test_openai_parse_response() -> None:
    response = openai_parse(
        {
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-9",
                                "function": {
                                    "name": "web_search",
                                    "arguments": '{"query": "agents"}',
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7},
        }
    )
    assert response.text == ""
    assert response.tool_calls[0].arguments == {"query": "agents"}
    assert response.usage == TokenUsage(input_tokens=12, output_tokens=7)


def test_anthropic_payload_maps_tool_loop() -> None:
    payload = anthropic_payload(_tool_loop_request())
    assert payload["system"] == "sys"
    assistant = payload["messages"][1]
    assert assistant["content"][0]["type"] == "tool_use"
    tool_result = payload["messages"][2]
    assert tool_result["role"] == "user"
    assert tool_result["content"][0]["type"] == "tool_result"
    assert payload["tools"][0]["input_schema"] == {"type": "object", "properties": {}}


def test_anthropic_parse_response() -> None:
    response = anthropic_parse(
        {
            "model": "claude-sonnet-4-6",
            "content": [
                {"type": "text", "text": "thinking aloud "},
                {
                    "type": "tool_use",
                    "id": "toolu-1",
                    "name": "calculator",
                    "input": {"expression": "2*2"},
                },
            ],
            "usage": {"input_tokens": 30, "output_tokens": 11},
        }
    )
    assert response.text == "thinking aloud "
    assert response.tool_calls[0].name == "calculator"
    assert response.usage.input_tokens == 30
