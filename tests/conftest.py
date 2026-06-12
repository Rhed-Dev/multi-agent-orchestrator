"""Shared fixtures: everything offline, everything deterministic."""

from __future__ import annotations

from pathlib import Path

import pytest

from multi_agent_orchestrator.bus import InMemoryBus
from multi_agent_orchestrator.providers.pricing import CostLedger
from multi_agent_orchestrator.tools import (
    FakeSearch,
    ToolRegistry,
    make_calculator_tool,
    make_file_read_tool,
    make_web_search_tool,
)
from multi_agent_orchestrator.tracing import TraceRecorder


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    """A scratch sandbox directory for file_read."""
    workdir = tmp_path / "sandbox"
    workdir.mkdir()
    (workdir / "notes.txt").write_text("alpha beta gamma", encoding="utf-8")
    return workdir


@pytest.fixture
def registry(sandbox: Path) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(make_calculator_tool())
    reg.register(make_file_read_tool(sandbox))
    reg.register(make_web_search_tool(FakeSearch()))
    return reg


@pytest.fixture
def recorder(tmp_path: Path) -> TraceRecorder:
    return TraceRecorder(sink_dir=tmp_path / "traces")


@pytest.fixture
def ledger() -> CostLedger:
    return CostLedger()


@pytest.fixture
def bus() -> InMemoryBus:
    return InMemoryBus()
