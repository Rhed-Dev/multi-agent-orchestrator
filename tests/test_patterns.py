"""Pattern orchestration: pipeline ordering, debate rounds, supervisor retries."""

from __future__ import annotations

import pytest

from multi_agent_orchestrator.agent import Agent
from multi_agent_orchestrator.bus import InMemoryBus
from multi_agent_orchestrator.demo import (
    build_demo_provider,
    build_pattern,
    debate_script,
    pipeline_script,
)
from multi_agent_orchestrator.patterns import (
    Debate,
    RetryPolicy,
    Supervisor,
    parse_subtasks,
    parse_verdict,
)
from multi_agent_orchestrator.providers import FakeLLM, LLMProvider, ScriptStep
from multi_agent_orchestrator.providers.pricing import CostLedger
from multi_agent_orchestrator.tools import ToolRegistry
from multi_agent_orchestrator.tracing import TraceRecorder

TASK = "evaluate typed message protocols"


def _agent(
    name: str,
    provider: LLMProvider,
    recorder: TraceRecorder,
    ledger: CostLedger,
) -> Agent:
    return Agent(
        name=name,
        role=name,
        system_prompt=f"You are {name}.",
        provider=provider,
        recorder=recorder,
        ledger=ledger,
    )


# --- pipeline ----------------------------------------------------------------


async def test_pipeline_runs_stages_in_order(
    registry: ToolRegistry, recorder: TraceRecorder, ledger: CostLedger, bus: InMemoryBus
) -> None:
    provider = build_demo_provider("pipeline", TASK)
    pipeline = build_pattern(
        "pipeline", provider=provider, registry=registry, bus=bus, recorder=recorder, ledger=ledger
    )
    result = await pipeline.run(TASK)

    assert result.status == "ok"
    assert result.final_answer == pipeline_script(TASK)["writer"][0].text
    agent_order = [span.name for span in recorder.spans() if span.kind == "agent"]
    assert agent_order == ["planner", "researcher", "writer"]
    assert result.details["stages"] == ["planner", "researcher", "writer"]


async def test_pipeline_researcher_actually_calls_the_tool(
    registry: ToolRegistry, recorder: TraceRecorder, ledger: CostLedger, bus: InMemoryBus
) -> None:
    provider = build_demo_provider("pipeline", TASK)
    pipeline = build_pattern(
        "pipeline", provider=provider, registry=registry, bus=bus, recorder=recorder, ledger=ledger
    )
    await pipeline.run(TASK)
    tool_spans = [span for span in recorder.spans() if span.kind == "tool"]
    assert [span.name for span in tool_spans] == ["web_search"]
    assert tool_spans[0].status == "ok"
    assert tool_spans[0].attrs["result_chars"] > 0


async def test_pipeline_charges_costs_to_each_stage(
    registry: ToolRegistry, recorder: TraceRecorder, ledger: CostLedger, bus: InMemoryBus
) -> None:
    provider = build_demo_provider("pipeline", TASK)
    pipeline = build_pattern(
        "pipeline", provider=provider, registry=registry, bus=bus, recorder=recorder, ledger=ledger
    )
    result = await pipeline.run(TASK)
    by_agent = ledger.by_agent()
    assert set(by_agent) == {"planner", "researcher", "writer"}
    assert by_agent["researcher"].calls == 2  # tool round + final answer
    assert result.total_cost_usd == ledger.total_cost > 0


# --- debate ------------------------------------------------------------------


async def test_debate_runs_requested_rounds_and_picks_winner(
    recorder: TraceRecorder, ledger: CostLedger, bus: InMemoryBus
) -> None:
    rounds = 3
    provider = FakeLLM(script=debate_script(TASK, rounds))
    debate = Debate(
        proponent=_agent("pro", provider, recorder, ledger),
        opponent=_agent("con", provider, recorder, ledger),
        judge=_agent("judge", provider, recorder, ledger),
        rounds=rounds,
        bus=bus,
        recorder=recorder,
        ledger=ledger,
    )
    result = await debate.run(TASK)

    assert result.status == "ok"
    assert result.details["winner"] == "pro"
    assert result.details["arguments"] == 2 * rounds
    speakers = [span.name for span in recorder.spans() if span.kind == "agent"]
    assert speakers == ["pro", "con"] * rounds + ["judge"]
    round_steps = [
        span.name for span in recorder.spans() if span.kind == "step" and "round" in span.name
    ]
    assert round_steps == [f"round-{n}" for n in range(1, rounds + 1)]


async def test_debate_unparseable_verdict_degrades_to_undecided(
    recorder: TraceRecorder, ledger: CostLedger, bus: InMemoryBus
) -> None:
    provider = FakeLLM(script={"judge": [ScriptStep(text="I simply cannot decide.")]})
    debate = Debate(
        proponent=_agent("pro", provider, recorder, ledger),
        opponent=_agent("con", provider, recorder, ledger),
        judge=_agent("judge", provider, recorder, ledger),
        rounds=1,
        bus=bus,
        recorder=recorder,
        ledger=ledger,
    )
    result = await debate.run(TASK)
    assert result.details["winner"] == "undecided"
    assert "cannot decide" in result.final_answer


def test_parse_verdict_extracts_embedded_json() -> None:
    verdict = parse_verdict('Sure! {"winner": "con", "reasoning": "tighter logic"} hope that helps')
    assert verdict.winner == "con"
    assert verdict.reasoning == "tighter logic"


def test_debate_rejects_zero_rounds(
    recorder: TraceRecorder, ledger: CostLedger, bus: InMemoryBus
) -> None:
    provider = FakeLLM()
    with pytest.raises(ValueError):
        Debate(
            proponent=_agent("pro", provider, recorder, ledger),
            opponent=_agent("con", provider, recorder, ledger),
            judge=_agent("judge", provider, recorder, ledger),
            rounds=0,
            bus=bus,
            recorder=recorder,
            ledger=ledger,
        )


# --- supervisor --------------------------------------------------------------


def _supervisor(
    provider: LLMProvider,
    workers: list[Agent],
    recorder: TraceRecorder,
    ledger: CostLedger,
    bus: InMemoryBus,
    policy: RetryPolicy,
) -> Supervisor:
    return Supervisor(
        supervisor=_agent("supervisor", provider, recorder, ledger),
        workers=workers,
        policy=policy,
        bus=bus,
        recorder=recorder,
        ledger=ledger,
    )


async def test_supervisor_happy_path(
    recorder: TraceRecorder, ledger: CostLedger, bus: InMemoryBus
) -> None:
    provider = FakeLLM(
        script={
            "supervisor": [
                ScriptStep(text='["look up facts", "write summary"]'),
                ScriptStep(text="combined final answer"),
            ],
            "w1": [ScriptStep(text="facts found")],
            "w2": [ScriptStep(text="summary written")],
        }
    )
    workers = [_agent("w1", provider, recorder, ledger), _agent("w2", provider, recorder, ledger)]
    pattern = _supervisor(
        provider, workers, recorder, ledger, bus, RetryPolicy(max_attempts=2, timeout_s=2.0)
    )
    result = await pattern.run(TASK)

    assert result.status == "ok"
    assert result.final_answer == "combined final answer"
    assert result.details["subtasks"] == ["look up facts", "write summary"]
    statuses = [entry["status"] for entry in result.details["results"]]
    assert statuses == ["ok", "ok"]
    attempts = [entry["attempt"] for entry in result.details["results"]]
    assert attempts == [1, 1]


async def test_supervisor_retries_failed_worker_then_succeeds(
    recorder: TraceRecorder, ledger: CostLedger, bus: InMemoryBus
) -> None:
    provider = FakeLLM(
        script={
            "supervisor": [
                ScriptStep(text='["only subtask"]'),
                ScriptStep(text="aggregated"),
            ],
            "w1": [
                ScriptStep(error="transient backend failure"),
                ScriptStep(text="recovered on retry"),
            ],
        }
    )
    workers = [_agent("w1", provider, recorder, ledger)]
    pattern = _supervisor(
        provider, workers, recorder, ledger, bus, RetryPolicy(max_attempts=3, timeout_s=2.0)
    )
    result = await pattern.run(TASK)

    assert result.status == "ok"
    (entry,) = result.details["results"]
    assert entry["status"] == "ok"
    assert entry["attempt"] == 2  # first attempt errored, second succeeded
    assert entry["output"] == "recovered on retry"


async def test_supervisor_timeout_fails_over_to_other_worker(
    recorder: TraceRecorder, ledger: CostLedger, bus: InMemoryBus
) -> None:
    provider = FakeLLM(
        script={
            "supervisor": [
                ScriptStep(text='["slow subtask"]'),
                ScriptStep(text="aggregated"),
            ],
            "w-slow": [ScriptStep(text="too late", delay_s=1.0)],
            "w-fast": [ScriptStep(text="rescued by failover")],
        }
    )
    workers = [
        _agent("w-slow", provider, recorder, ledger),
        _agent("w-fast", provider, recorder, ledger),
    ]
    pattern = _supervisor(
        provider, workers, recorder, ledger, bus, RetryPolicy(max_attempts=2, timeout_s=0.15)
    )
    result = await pattern.run(TASK)

    assert result.status == "ok"
    (entry,) = result.details["results"]
    assert entry["attempt"] == 2  # attempt 1 timed out on w-slow, attempt 2 hit w-fast
    assert entry["output"] == "rescued by failover"
    dispatch = next(
        span for span in recorder.spans() if span.kind == "step" and span.name == "dispatch-sub-0"
    )
    assert dispatch.attrs["attempts"] == 2
    assert dispatch.attrs["attempt_1_worker"] == "w-slow"
    assert dispatch.attrs["attempt_2_worker"] == "w-fast"


async def test_supervisor_marks_run_failed_after_exhausting_retries(
    recorder: TraceRecorder, ledger: CostLedger, bus: InMemoryBus
) -> None:
    provider = FakeLLM(
        script={
            "supervisor": [
                ScriptStep(text='["doomed subtask"]'),
                ScriptStep(text="partial aggregate"),
            ],
            "w1": [ScriptStep(error="boom"), ScriptStep(error="boom again")],
        }
    )
    workers = [_agent("w1", provider, recorder, ledger)]
    pattern = _supervisor(
        provider, workers, recorder, ledger, bus, RetryPolicy(max_attempts=2, timeout_s=2.0)
    )
    result = await pattern.run(TASK)

    assert result.status == "failed"
    (entry,) = result.details["results"]
    assert entry["status"] == "error"
    assert "all 2 attempts failed" in entry["error"]


def test_parse_subtasks_falls_back_to_whole_task() -> None:
    assert parse_subtasks("not json at all", fallback="the task") == ["the task"]
    assert parse_subtasks('Here you go: ["a", "b"] done', fallback="x") == ["a", "b"]
    assert parse_subtasks("[]", fallback="x") == ["x"]
