"""API surface: run lifecycle, trace endpoint, SSE events, validation."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from multi_agent_orchestrator.api import create_app


@pytest.fixture
async def client(tmp_path: Path) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(trace_dir=tmp_path / "traces")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as test_client:
        yield test_client


async def _wait_for_completion(
    client: httpx.AsyncClient, run_id: str, timeout: float = 5.0
) -> dict[str, Any]:
    async with asyncio.timeout(timeout):
        while True:
            response = await client.get(f"/runs/{run_id}")
            assert response.status_code == 200
            body: dict[str, Any] = response.json()
            if body["status"] in ("ok", "failed"):
                return body
            await asyncio.sleep(0.01)


async def test_create_and_complete_pipeline_run(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/runs", json={"pattern": "pipeline", "task": "compare typed vs free-text agent comms"}
    )
    assert response.status_code == 202
    created = response.json()
    assert created["status"] in ("pending", "running")

    body = await _wait_for_completion(client, created["id"])
    assert body["status"] == "ok"
    assert body["result"]["pattern"] == "pipeline"
    assert body["result"]["final_answer"]
    assert body["result"]["input_tokens"] > 0


async def test_trace_endpoint_returns_tree(client: httpx.AsyncClient) -> None:
    created = (
        await client.post("/runs", json={"pattern": "debate", "task": "tabs vs spaces"})
    ).json()
    await _wait_for_completion(client, created["id"])

    response = await client.get(f"/runs/{created['id']}/trace")
    assert response.status_code == 200
    trace = response.json()
    assert trace["run_id"] == created["id"]
    assert trace["span_count"] > 0
    (root,) = trace["tree"]
    assert root["kind"] == "run"
    assert root["name"] == "debate"


async def test_sse_stream_replays_and_terminates(client: httpx.AsyncClient) -> None:
    created = (
        await client.post("/runs", json={"pattern": "pipeline", "task": "stream me"})
    ).json()

    events: list[dict[str, Any]] = []
    async with asyncio.timeout(10):
        async with client.stream("GET", f"/runs/{created['id']}/events") as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[len("data: ") :]))

    types = [event["type"] for event in events]
    assert types[0] == "span_start"
    assert types[-1] == "run_finished"
    span_names = {event["span"]["name"] for event in events if "span" in event}
    assert {"planner", "researcher", "writer"} <= span_names


async def test_list_runs(client: httpx.AsyncClient) -> None:
    created = (
        await client.post("/runs", json={"pattern": "pipeline", "task": "list me"})
    ).json()
    await _wait_for_completion(client, created["id"])
    listing = (await client.get("/runs")).json()
    assert any(entry["id"] == created["id"] for entry in listing)


async def test_unknown_run_is_404(client: httpx.AsyncClient) -> None:
    assert (await client.get("/runs/nope")).status_code == 404
    assert (await client.get("/runs/nope/trace")).status_code == 404


async def test_invalid_pattern_is_422(client: httpx.AsyncClient) -> None:
    response = await client.post("/runs", json={"pattern": "swarm", "task": "x"})
    assert response.status_code == 422


async def test_extra_fields_rejected(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/runs", json={"pattern": "pipeline", "task": "x", "admin": True}
    )
    assert response.status_code == 422
