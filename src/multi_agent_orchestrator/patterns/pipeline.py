"""Pipeline pattern: a fixed chain of agents, handed off over the bus.

Classic research-pipeline shape (planner -> researcher -> writer): each stage
receives the upstream message from its mailbox, produces output, and forwards
a typed message to the next stage. The final stage emits a
:class:`~multi_agent_orchestrator.messages.FinalAnswer` back to the
orchestrator mailbox.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from ..agent import Agent
from ..bus import Bus
from ..messages import (
    AgentMessage,
    Envelope,
    FinalAnswer,
    FindingsReport,
    TaskAssignment,
)
from ..providers.pricing import CostLedger
from ..tracing.recorder import TraceRecorder
from .base import BasePattern, PatternResult

ORCHESTRATOR = "orchestrator"


def _stage_prompt(message: AgentMessage, task: str) -> str:
    if isinstance(message, TaskAssignment):
        return f"Task: {message.task}"
    if isinstance(message, FindingsReport):
        return (
            f"Task: {task}\n\nUpstream findings:\n{message.findings}\n\n"
            "Build on these findings for your part of the work."
        )
    return f"Task: {task}\n\nUpstream message: {message.model_dump_json()}"


class Pipeline(BasePattern):
    """Sequential stages with typed handoffs over the message bus."""

    name: ClassVar[str] = "pipeline"

    def __init__(
        self,
        *,
        stages: Sequence[Agent],
        bus: Bus,
        recorder: TraceRecorder,
        ledger: CostLedger,
    ) -> None:
        super().__init__(bus=bus, recorder=recorder, ledger=ledger)
        if not stages:
            raise ValueError("pipeline requires at least one stage")
        self._stages = list(stages)

    async def run(self, task: str) -> PatternResult:
        with self._recorder.span("run", self.name, task=task):
            await self._bus.send(
                Envelope(
                    sender=ORCHESTRATOR,
                    recipient=self._stages[0].name,
                    message=TaskAssignment(task=task),
                )
            )
            output = ""
            for index, stage in enumerate(self._stages):
                envelope = await self._bus.receive(stage.name)
                with self._recorder.span("step", f"stage-{index}:{stage.name}"):
                    output = await stage.respond(_stage_prompt(envelope.message, task))
                is_last = index == len(self._stages) - 1
                next_message: AgentMessage = (
                    FinalAnswer(content=output)
                    if is_last
                    else FindingsReport(findings=output)
                )
                recipient = ORCHESTRATOR if is_last else self._stages[index + 1].name
                await self._bus.send(
                    Envelope(sender=stage.name, recipient=recipient, message=next_message)
                )
            final = await self._bus.receive(ORCHESTRATOR)
            assert isinstance(final.message, FinalAnswer)
            return self._result(
                task,
                "ok",
                final.message.content,
                stages=[stage.name for stage in self._stages],
            )
