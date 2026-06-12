"""Agent behaviour: tool loop, access control, runaway protection, scratchpad."""

from __future__ import annotations

import pytest

from multi_agent_orchestrator.agent import Agent, AgentError
from multi_agent_orchestrator.providers import FakeLLM, ScriptStep
from multi_agent_orchestrator.providers.base import ToolCallRequest
from multi_agent_orchestrator.providers.pricing import CostLedger
from multi_agent_orchestrator.tools import ToolRegistry
from multi_agent_orchestrator.tracing import TraceRecorder


def _call(name: str = "calculator", **arguments: object) -> ToolCallRequest:
    return ToolCallRequest(id="call-1", name=name, arguments=dict(arguments))


def _agent(
    provider: FakeLLM,
    registry: ToolRegistry,
    recorder: TraceRecorder,
    ledger: CostLedger,
    tools: tuple[str, ...] = ("calculator",),
    max_tool_rounds: int = 4,
) -> Agent:
    return Agent(
        name="worker",
        role="worker",
        system_prompt="Do the work.",
        provider=provider,
        recorder=recorder,
        ledger=ledger,
        registry=registry,
        tools=tools,
        max_tool_rounds=max_tool_rounds,
    )


async def test_tool_loop_feeds_result_back(
    registry: ToolRegistry, recorder: TraceRecorder, ledger: CostLedger
) -> None:
    provider = FakeLLM(
        script={
            "worker": [
                ScriptStep(tool_calls=[_call(expression="6 * 7")]),
                ScriptStep(text="the answer is 42"),
            ]
        }
    )
    agent = _agent(provider, registry, recorder, ledger)
    assert await agent.respond("multiply") == "the answer is 42"
    llm_spans = [span for span in recorder.spans() if span.kind == "llm"]
    assert len(llm_spans) == 2
    tool_span = next(span for span in recorder.spans() if span.kind == "tool")
    assert tool_span.attrs["arguments"] == {"expression": "6 * 7"}


async def test_agent_cannot_use_ungrasped_tool(
    registry: ToolRegistry, recorder: TraceRecorder, ledger: CostLedger
) -> None:
    """A tool call outside the agent's allowlist is rejected and surfaced."""
    provider = FakeLLM(
        script={
            "worker": [
                ScriptStep(tool_calls=[_call(name="file_read", path="notes.txt")]),
                ScriptStep(text="understood, access denied"),
            ]
        }
    )
    agent = _agent(provider, registry, recorder, ledger, tools=("calculator",))
    assert await agent.respond("read the file") == "understood, access denied"
    tool_span = next(span for span in recorder.spans() if span.kind == "tool")
    assert tool_span.status == "error"
    assert "no access" in tool_span.attrs["error"]


async def test_runaway_tool_loop_raises(
    registry: ToolRegistry, recorder: TraceRecorder, ledger: CostLedger
) -> None:
    looping = [ScriptStep(tool_calls=[_call(expression="1+1")]) for _ in range(10)]
    provider = FakeLLM(script={"worker": looping})
    agent = _agent(provider, registry, recorder, ledger, max_tool_rounds=2)
    with pytest.raises(AgentError, match="exceeded 2 tool rounds"):
        await agent.respond("loop forever")


async def test_costs_are_charged_per_agent(
    registry: ToolRegistry, recorder: TraceRecorder, ledger: CostLedger
) -> None:
    provider = FakeLLM(script={"worker": [ScriptStep(text="done")]})
    agent = _agent(provider, registry, recorder, ledger)
    await agent.respond("work")
    by_agent = ledger.by_agent()
    assert by_agent["worker"].calls == 1
    assert by_agent["worker"].cost > 0


def test_scratchpad_memory(
    registry: ToolRegistry, recorder: TraceRecorder, ledger: CostLedger
) -> None:
    agent = _agent(FakeLLM(), registry, recorder, ledger)
    agent.remember("user prefers terse answers")
    assert agent.scratchpad == ["user prefers terse answers"]


def test_tools_without_registry_rejected(
    recorder: TraceRecorder, ledger: CostLedger
) -> None:
    with pytest.raises(ValueError, match="no registry"):
        Agent(
            name="broken",
            role="broken",
            system_prompt="",
            provider=FakeLLM(),
            recorder=recorder,
            ledger=ledger,
            tools=("calculator",),
        )
