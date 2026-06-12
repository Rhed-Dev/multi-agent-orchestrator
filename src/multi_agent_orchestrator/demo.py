"""Offline wiring: scripted FakeLLM responses and a pattern factory.

This module is what makes the repo runnable with zero credentials: when no
provider key is configured, ``build_demo_provider`` returns a FakeLLM whose
script is derived deterministically from the task, so the demo, the API, and
the tests all exercise the *real* orchestration code paths — bus, tracing,
tools, retries — with reproducible model output.
"""

from __future__ import annotations

import os
from pathlib import Path

from .agent import Agent
from .bus import Bus, InMemoryBus
from .patterns import BasePattern, Debate, Pipeline, RetryPolicy, Supervisor
from .patterns.base import PatternResult
from .providers import FakeLLM, LLMProvider, ScriptStep, provider_from_env
from .providers.base import ToolCallRequest
from .providers.pricing import CostLedger
from .tools import (
    ToolRegistry,
    make_calculator_tool,
    make_file_read_tool,
    make_web_search_tool,
    search_backend_from_env,
)
from .tracing import TraceRecorder

DEFAULT_TASK = "Explain why typed message protocols beat free-text chatter between AI agents"
DEFAULT_TRACE_DIR = Path("artifacts/traces")


def build_registry(workdir: Path | None = None) -> ToolRegistry:
    """Registry with the three built-in tools, search backend from env."""
    registry = ToolRegistry()
    registry.register(make_calculator_tool())
    registry.register(make_file_read_tool(workdir or Path.cwd()))
    registry.register(make_web_search_tool(search_backend_from_env()))
    return registry


def pipeline_script(task: str) -> dict[str, list[ScriptStep]]:
    """Deterministic planner -> researcher (with tool call) -> writer script."""
    return {
        "planner": [
            ScriptStep(
                text=(
                    f"Plan for: {task}\n"
                    "1. Search for prior art and supporting evidence.\n"
                    "2. Extract the strongest findings with sources.\n"
                    "3. Write a concise final answer grounded in the findings."
                )
            )
        ],
        "researcher": [
            ScriptStep(
                tool_calls=[
                    ToolCallRequest(
                        id="call-search-1",
                        name="web_search",
                        arguments={"query": task, "max_results": 3},
                    )
                ]
            ),
            ScriptStep(
                text=(
                    "Findings: typed, schema-validated messages fail fast at the "
                    "boundary, make handoffs machine-checkable, and let a supervisor "
                    "retry failures deterministically. Sources: see web_search results "
                    "in the trace."
                )
            ),
        ],
        "writer": [
            ScriptStep(
                text=(
                    f"Answer to '{task}': typed messages turn agent coordination from "
                    "prompt-engineering into software engineering — every handoff is a "
                    "validated contract, so failures surface at the boundary, retries "
                    "are safe to automate, and the whole run is auditable from its "
                    "trace."
                )
            )
        ],
    }


def debate_script(task: str, rounds: int) -> dict[str, list[ScriptStep]]:
    script: dict[str, list[ScriptStep]] = {"pro": [], "con": []}
    for round_number in range(1, rounds + 1):
        script["pro"].append(
            ScriptStep(
                text=f"(pro, r{round_number}) {task}: explicit contracts catch errors early."
            )
        )
        script["con"].append(
            ScriptStep(
                text=f"(con, r{round_number}) {task}: schemas add friction; prose is flexible."
            )
        )
    script["judge"] = [
        ScriptStep(
            text=(
                '{"winner": "pro", "reasoning": "The pro side showed concrete failure '
                "modes that typed contracts prevent, while the con side's flexibility "
                'argument conceded silent corruption."}'
            )
        )
    ]
    return script


def supervisor_script(task: str) -> dict[str, list[ScriptStep]]:
    return {
        "supervisor": [
            ScriptStep(
                text=(
                    f'["Research background for: {task}", '
                    f'"Draft the core analysis for: {task}", '
                    f'"Review and tighten the draft for: {task}"]'
                )
            ),
            ScriptStep(
                text=(
                    f"Combined result for '{task}': background research, core analysis, "
                    "and review completed across three workers; see worker outputs in "
                    "the trace for the full breakdown."
                )
            ),
        ],
    }


def build_demo_provider(pattern: str, task: str, rounds: int = 2) -> FakeLLM:
    """A FakeLLM scripted for the given pattern; unscripted agents fall back
    to deterministic synthesized replies."""
    if pattern == "pipeline":
        return FakeLLM(script=pipeline_script(task))
    if pattern == "debate":
        return FakeLLM(script=debate_script(task, rounds))
    if pattern == "supervisor":
        return FakeLLM(script=supervisor_script(task))
    raise ValueError(f"unknown pattern {pattern!r}")


def build_pattern(
    pattern: str,
    *,
    provider: LLMProvider,
    registry: ToolRegistry,
    bus: Bus,
    recorder: TraceRecorder,
    ledger: CostLedger,
    rounds: int = 2,
    policy: RetryPolicy | None = None,
) -> BasePattern:
    """Construct a runnable pattern with a standard agent cast."""

    def make(
        name: str,
        role: str,
        system_prompt: str,
        tools: tuple[str, ...] = (),
    ) -> Agent:
        return Agent(
            name=name,
            role=role,
            system_prompt=system_prompt,
            provider=provider,
            recorder=recorder,
            ledger=ledger,
            registry=registry if tools else None,
            tools=tools,
        )

    if pattern == "pipeline":
        stages = [
            make("planner", "planning", "You break tasks into crisp steps."),
            make(
                "researcher",
                "research",
                "You gather evidence. Use the web_search tool before answering.",
                tools=("web_search", "calculator"),
            ),
            make("writer", "writing", "You write concise, well-grounded answers."),
        ]
        return Pipeline(stages=stages, bus=bus, recorder=recorder, ledger=ledger)
    if pattern == "debate":
        return Debate(
            proponent=make("pro", "advocate", "Argue FOR the motion."),
            opponent=make("con", "critic", "Argue AGAINST the motion."),
            judge=make("judge", "judge", "You judge debates impartially."),
            rounds=rounds,
            bus=bus,
            recorder=recorder,
            ledger=ledger,
        )
    if pattern == "supervisor":
        workers = [
            make(
                f"worker-{index}",
                "worker",
                "You complete one focused subtask at a time.",
                tools=("web_search", "calculator", "file_read"),
            )
            for index in range(1, 4)
        ]
        return Supervisor(
            supervisor=make(
                "supervisor", "supervision", "You decompose work and synthesize results."
            ),
            workers=workers,
            policy=policy,
            bus=bus,
            recorder=recorder,
            ledger=ledger,
        )
    raise ValueError(f"unknown pattern {pattern!r}")


async def run_demo(
    pattern: str = "pipeline",
    task: str = DEFAULT_TASK,
    rounds: int = 2,
    trace_dir: Path | None = None,
) -> tuple[PatternResult, TraceRecorder, CostLedger]:
    """Run one pattern end-to-end: real provider if keyed, FakeLLM otherwise."""
    provider = provider_from_env() or build_demo_provider(pattern, task, rounds)
    sink = trace_dir if trace_dir is not None else Path(
        os.environ.get("TRACE_DIR", "").strip() or DEFAULT_TRACE_DIR
    )
    recorder = TraceRecorder(sink_dir=sink)
    ledger = CostLedger()
    runnable = build_pattern(
        pattern,
        provider=provider,
        registry=build_registry(),
        bus=InMemoryBus(),
        recorder=recorder,
        ledger=ledger,
        rounds=rounds,
    )
    result = await runnable.run(task)
    return result, recorder, ledger
