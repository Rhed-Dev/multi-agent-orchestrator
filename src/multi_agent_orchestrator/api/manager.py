"""Run lifecycle management for the HTTP API.

Each POST /runs creates a RunState, builds a pattern (real provider when
keyed, scripted FakeLLM otherwise), and executes it as a background asyncio
task. The trace recorder's listener fans span start/end events out to SSE
subscribers, and every event is also kept in an ordered log so late
subscribers replay history before tailing live events.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import ConfigDict, Field

from ..bus import InMemoryBus
from ..demo import build_demo_provider, build_pattern, build_registry
from ..ids import new_id, utcnow
from ..messages import StrictModel
from ..patterns import RetryPolicy
from ..patterns.base import PatternResult
from ..providers import provider_from_env
from ..providers.pricing import CostLedger
from ..tracing import Span, TraceRecorder

PatternName = Literal["pipeline", "debate", "supervisor"]
RunStatusName = Literal["pending", "running", "ok", "failed"]

_SENTINEL: dict[str, Any] = {}


class RunRequest(StrictModel):
    """POST /runs body: pick a pattern and a task, tune pattern knobs."""

    pattern: PatternName
    task: str = Field(min_length=1, max_length=4000)
    rounds: int = Field(default=2, ge=1, le=6, description="Debate rounds")
    max_attempts: int = Field(default=3, ge=1, le=5, description="Supervisor retry budget")
    timeout_s: float = Field(default=30.0, gt=0, le=300, description="Supervisor attempt timeout")


class RunStatus(StrictModel):
    """Public view of one run."""

    model_config = ConfigDict(extra="forbid")

    id: str
    pattern: PatternName
    task: str
    status: RunStatusName
    created_at: datetime
    result: PatternResult | None = None
    error: str | None = None


@dataclass
class RunState:
    request: RunRequest
    recorder: TraceRecorder
    ledger: CostLedger
    created_at: datetime = field(default_factory=utcnow)
    status: RunStatusName = "pending"
    result: PatternResult | None = None
    error: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    subscribers: list[asyncio.Queue[dict[str, Any]]] = field(default_factory=list)
    task_handle: asyncio.Task[None] | None = None

    @property
    def done(self) -> bool:
        return self.status in ("ok", "failed")


class RunNotFoundError(KeyError):
    """No run with that id."""


class RunManager:
    """Creates, executes, and exposes runs."""

    def __init__(self, trace_dir: Path) -> None:
        self._trace_dir = trace_dir
        self._runs: dict[str, RunState] = {}

    def _state(self, run_id: str) -> RunState:
        try:
            return self._runs[run_id]
        except KeyError as exc:
            raise RunNotFoundError(run_id) from exc

    def _status_view(self, run_id: str, state: RunState) -> RunStatus:
        return RunStatus(
            id=run_id,
            pattern=state.request.pattern,
            task=state.request.task,
            status=state.status,
            created_at=state.created_at,
            result=state.result,
            error=state.error,
        )

    async def create(self, request: RunRequest) -> RunStatus:
        run_id = new_id()
        recorder = TraceRecorder(
            run_id=run_id,
            sink_dir=self._trace_dir,
            listener=lambda phase, span: self._on_span(run_id, phase, span),
        )
        state = RunState(request=request, recorder=recorder, ledger=CostLedger())
        self._runs[run_id] = state
        state.task_handle = asyncio.create_task(self._execute(run_id))
        return self._status_view(run_id, state)

    async def _execute(self, run_id: str) -> None:
        state = self._state(run_id)
        request = state.request
        state.status = "running"
        provider = provider_from_env() or build_demo_provider(
            request.pattern, request.task, request.rounds
        )
        pattern = build_pattern(
            request.pattern,
            provider=provider,
            registry=build_registry(),
            bus=InMemoryBus(),
            recorder=state.recorder,
            ledger=state.ledger,
            rounds=request.rounds,
            policy=RetryPolicy(max_attempts=request.max_attempts, timeout_s=request.timeout_s),
        )
        try:
            result = await pattern.run(request.task)
            state.result = result
            state.status = "ok" if result.status == "ok" else "failed"
        except Exception as exc:  # run boundary: report, don't crash the server
            state.status = "failed"
            state.error = f"{type(exc).__name__}: {exc}"
        self._publish(
            run_id,
            {"type": "run_finished", "run_id": run_id, "status": state.status},
        )
        for queue in state.subscribers:
            queue.put_nowait(_SENTINEL)

    def _on_span(self, run_id: str, phase: str, span: Span) -> None:
        event = {
            "type": f"span_{phase}",
            "run_id": run_id,
            "span": span.model_dump(mode="json"),
        }
        self._publish(run_id, event)

    def _publish(self, run_id: str, event: dict[str, Any]) -> None:
        state = self._runs.get(run_id)
        if state is None:
            return
        state.events.append(event)
        for queue in state.subscribers:
            queue.put_nowait(event)

    def get(self, run_id: str) -> RunStatus:
        return self._status_view(run_id, self._state(run_id))

    def list_runs(self) -> list[RunStatus]:
        return [self._status_view(run_id, state) for run_id, state in self._runs.items()]

    def trace(self, run_id: str) -> dict[str, Any]:
        state = self._state(run_id)
        return {
            "run_id": run_id,
            "status": state.status,
            "span_count": len(state.recorder.spans()),
            "tree": state.recorder.tree(),
        }

    async def stream(self, run_id: str) -> Any:
        """Async iterator of events: full replay, then live until run end."""
        state = self._state(run_id)
        if state.done:
            # Finished run: the event log is complete, replay it verbatim.
            for event in list(state.events):
                yield event
            return
        # Live run: subscribe first, then replay the snapshot taken in the same
        # synchronous block — events after the snapshot arrive via the queue,
        # so nothing is duplicated or dropped. The sentinel is guaranteed to
        # reach this queue because the run was not done when we subscribed.
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        state.subscribers.append(queue)
        replay = list(state.events)
        try:
            for event in replay:
                yield event
            while True:
                event = await queue.get()
                if event is _SENTINEL:
                    return
                yield event
        finally:
            state.subscribers.remove(queue)
