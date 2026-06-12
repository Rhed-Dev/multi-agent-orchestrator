"""Trace span model: run -> agent -> step -> llm/tool, as a flat span list.

Spans persist as one JSON line each, so a trace file can be streamed, tailed,
and rebuilt into a tree without loading anything else into memory.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..ids import new_id

SpanKind = Literal["run", "agent", "step", "llm", "tool"]
SpanStatus = Literal["running", "ok", "error"]


class Span(BaseModel):
    """One timed unit of work inside a run."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=new_id)
    run_id: str
    parent_id: str | None = None
    kind: SpanKind
    name: str
    started_at: float
    ended_at: float | None = None
    status: SpanStatus = "running"
    attrs: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration_ms(self) -> float | None:
        if self.ended_at is None:
            return None
        return (self.ended_at - self.started_at) * 1000.0
