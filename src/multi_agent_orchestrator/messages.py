"""Typed agent-to-agent message protocol.

Agents never exchange free-form strings on the bus. Every message is one of the
pydantic models below, carried inside an :class:`Envelope`. The discriminated
union (`AgentMessage`) means a recipient can pattern-match on ``message.type``
and the payload is guaranteed to have the fields that type promises — malformed
messages fail validation at the boundary instead of corrupting a run later.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .ids import new_id, utcnow


class StrictModel(BaseModel):
    """Base model: unknown fields are rejected rather than silently dropped."""

    model_config = ConfigDict(extra="forbid")


class TaskAssignment(StrictModel):
    """Work handed to an agent. Carries retry bookkeeping for supervised runs."""

    type: Literal["task_assignment"] = "task_assignment"
    task: str
    context: str = ""
    subtask_id: str = ""
    attempt: int = 1


class FindingsReport(StrictModel):
    """Intermediate research output passed between pipeline stages."""

    type: Literal["findings_report"] = "findings_report"
    findings: str
    sources: list[str] = Field(default_factory=list)


class Argument(StrictModel):
    """One side's contribution to a debate round."""

    type: Literal["argument"] = "argument"
    position: Literal["pro", "con"]
    round: int
    content: str


class Critique(StrictModel):
    """A targeted rebuttal of a prior argument or draft."""

    type: Literal["critique"] = "critique"
    round: int
    content: str


class Verdict(StrictModel):
    """A judge agent's decision after a debate."""

    type: Literal["verdict"] = "verdict"
    winner: str
    reasoning: str


class WorkResult(StrictModel):
    """A worker's report back to its supervisor for one subtask attempt."""

    type: Literal["work_result"] = "work_result"
    subtask_id: str
    attempt: int
    status: Literal["ok", "error"]
    output: str = ""
    error: str = ""


class FinalAnswer(StrictModel):
    """The terminal output of a pattern run."""

    type: Literal["final_answer"] = "final_answer"
    content: str


AgentMessage = Annotated[
    TaskAssignment | FindingsReport | Argument | Critique | Verdict | WorkResult | FinalAnswer,
    Field(discriminator="type"),
]


class Envelope(StrictModel):
    """Addressed wrapper for a message travelling on the bus.

    Envelopes serialize cleanly to JSON (used by the Redis backend) and
    round-trip back into the correct concrete message type thanks to the
    discriminated union.
    """

    id: str = Field(default_factory=new_id)
    sender: str
    recipient: str
    created_at: datetime = Field(default_factory=utcnow)
    message: AgentMessage
