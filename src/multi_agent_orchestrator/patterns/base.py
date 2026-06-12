"""Shared base for coordination patterns.

A pattern is a composable class wiring agents to a bus, a trace recorder, and
a cost ledger. ``run(task)`` returns a :class:`PatternResult` with the final
answer plus run-level accounting, so callers (CLI, API, tests) treat every
pattern identically.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..bus import Bus
from ..providers.pricing import CostLedger
from ..tracing.recorder import TraceRecorder


class PatternResult(BaseModel):
    """Outcome of one pattern run, with usage and cost totals."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    pattern: str
    task: str
    status: Literal["ok", "failed"]
    final_answer: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost_usd: Decimal = Decimal("0")
    details: dict[str, Any] = Field(default_factory=dict)


class BasePattern(ABC):
    """Common wiring for all coordination patterns."""

    name: ClassVar[str] = "base"

    def __init__(self, *, bus: Bus, recorder: TraceRecorder, ledger: CostLedger) -> None:
        self._bus = bus
        self._recorder = recorder
        self._ledger = ledger

    @abstractmethod
    async def run(self, task: str) -> PatternResult:
        """Execute the pattern end-to-end for one task."""

    def _result(
        self,
        task: str,
        status: Literal["ok", "failed"],
        final_answer: str,
        **details: Any,
    ) -> PatternResult:
        usage = self._ledger.total_usage
        return PatternResult(
            run_id=self._recorder.run_id,
            pattern=self.name,
            task=task,
            status=status,
            final_answer=final_answer,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_cost_usd=self._ledger.total_cost,
            details=dict(details),
        )
