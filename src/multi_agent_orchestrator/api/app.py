"""FastAPI service exposing the orchestrator.

Endpoints:

* ``POST /runs``                — start a run (pattern + task), returns 202.
* ``GET  /runs``                — list runs.
* ``GET  /runs/{id}``           — run status and result.
* ``GET  /runs/{id}/events``    — live SSE stream of span events.
* ``GET  /runs/{id}/trace``     — the full span tree.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from .. import __version__
from .manager import RunManager, RunNotFoundError, RunRequest, RunStatus

DEFAULT_TRACE_DIR = Path("artifacts/traces")


def create_app(trace_dir: Path | None = None) -> FastAPI:
    """App factory (usable with ``uvicorn --factory``)."""
    sink = trace_dir if trace_dir is not None else Path(
        os.environ.get("TRACE_DIR", "").strip() or DEFAULT_TRACE_DIR
    )
    manager = RunManager(trace_dir=sink)
    app = FastAPI(
        title="multi-agent-orchestrator",
        version=__version__,
        description="Typed multi-agent workflows with full execution traces.",
    )
    app.state.manager = manager

    def _get_or_404(run_id: str) -> RunStatus:
        try:
            return manager.get(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"unknown run {run_id!r}") from exc

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/runs", status_code=202)
    async def create_run(request: RunRequest) -> RunStatus:
        return await manager.create(request)

    @app.get("/runs")
    async def list_runs() -> list[RunStatus]:
        return manager.list_runs()

    @app.get("/runs/{run_id}")
    async def get_run(run_id: str) -> RunStatus:
        return _get_or_404(run_id)

    @app.get("/runs/{run_id}/trace")
    async def get_trace(run_id: str) -> dict[str, Any]:
        _get_or_404(run_id)
        return manager.trace(run_id)

    @app.get("/runs/{run_id}/events")
    async def stream_events(run_id: str) -> StreamingResponse:
        _get_or_404(run_id)

        async def event_source() -> AsyncIterator[str]:
            async for event in manager.stream(run_id):
                yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

        return StreamingResponse(event_source(), media_type="text/event-stream")

    return app
