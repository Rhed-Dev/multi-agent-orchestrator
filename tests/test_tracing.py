"""Trace integrity: nesting, persistence, round-trips, and rendering."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from multi_agent_orchestrator.bus import InMemoryBus
from multi_agent_orchestrator.demo import build_demo_provider, build_pattern
from multi_agent_orchestrator.providers.pricing import CostLedger
from multi_agent_orchestrator.tools import ToolRegistry
from multi_agent_orchestrator.tracing import TraceRecorder, load_spans, render_tree

TASK = "trace integrity check"


def test_spans_nest_via_context(recorder: TraceRecorder) -> None:
    with (
        recorder.span("run", "outer") as outer,
        recorder.span("step", "middle") as middle,
        recorder.span("tool", "inner") as inner,
    ):
        pass
    assert outer.parent_id is None
    assert middle.parent_id == outer.id
    assert inner.parent_id == middle.id
    assert all(span.status == "ok" for span in recorder.spans())


def test_span_records_error_and_reraises(recorder: TraceRecorder) -> None:
    with pytest.raises(RuntimeError), recorder.span("step", "explodes"):
        raise RuntimeError("kaboom")
    (span,) = recorder.spans()
    assert span.status == "error"
    assert "kaboom" in span.attrs["error"]
    assert span.ended_at is not None


async def test_nesting_survives_task_boundaries(recorder: TraceRecorder) -> None:
    """Spans opened inside asyncio.create_task children parent correctly."""

    async def child() -> None:
        with recorder.span("step", "in-task"):
            await asyncio.sleep(0)

    with recorder.span("run", "parent") as parent:
        task = asyncio.create_task(child())
        await task
    child_span = next(span for span in recorder.spans() if span.name == "in-task")
    assert child_span.parent_id == parent.id


async def test_full_run_trace_tree_integrity(
    registry: ToolRegistry, tmp_path: Path, ledger: CostLedger
) -> None:
    recorder = TraceRecorder(sink_dir=tmp_path / "traces")
    pipeline = build_pattern(
        "pipeline",
        provider=build_demo_provider("pipeline", TASK),
        registry=registry,
        bus=InMemoryBus(),
        recorder=recorder,
        ledger=ledger,
    )
    await pipeline.run(TASK)

    spans = recorder.spans()
    by_id = {span.id: span for span in spans}
    roots = [span for span in spans if span.parent_id is None]
    assert len(roots) == 1 and roots[0].kind == "run"
    for span in spans:
        assert span.run_id == recorder.run_id
        assert span.status == "ok"
        assert span.ended_at is not None and span.ended_at >= span.started_at
        if span.parent_id is not None:
            parent = by_id[span.parent_id]
            assert parent.started_at <= span.started_at + 1e-6
    kinds = {span.kind for span in spans}
    assert kinds == {"run", "step", "agent", "llm", "tool"}

    # The persisted JSONL must rebuild into the identical span set.
    assert recorder.sink_path is not None
    reloaded = load_spans(recorder.sink_path)
    assert {span.id for span in reloaded} == set(by_id)
    assert all(span.status == "ok" for span in reloaded)


async def test_trace_tree_endpoint_shape(
    registry: ToolRegistry, recorder: TraceRecorder, ledger: CostLedger
) -> None:
    pipeline = build_pattern(
        "pipeline",
        provider=build_demo_provider("pipeline", TASK),
        registry=registry,
        bus=InMemoryBus(),
        recorder=recorder,
        ledger=ledger,
    )
    await pipeline.run(TASK)
    (root,) = recorder.tree()
    assert root["kind"] == "run"
    assert root["duration_ms"] is not None
    stage_names = [child["name"] for child in root["children"] if child["kind"] == "step"]
    assert stage_names == [
        "stage-0:planner",
        "stage-1:researcher",
        "stage-2:writer",
    ]


def test_render_tree_outputs_ascii_tree(recorder: TraceRecorder) -> None:
    with recorder.span("run", "demo"):
        with recorder.span("agent", "planner"):
            pass
        with recorder.span("agent", "writer"):
            pass
    rendered = render_tree(recorder.spans())
    assert "run:demo" in rendered
    assert "├── agent:planner" in rendered
    assert "└── agent:writer" in rendered
