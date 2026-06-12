"""Debate pattern: two agents argue for N rounds, a judge decides.

Each round both sides speak (pro first), seeing the running transcript. The
arguments are also published to the judge's mailbox as typed
:class:`~multi_agent_orchestrator.messages.Argument` envelopes; after the
final round the judge drains its mailbox and returns a verdict as JSON, which
is parsed defensively (an unparseable verdict degrades to ``undecided`` rather
than crashing the run).
"""

from __future__ import annotations

import json
from typing import ClassVar

from ..agent import Agent
from ..bus import Bus
from ..messages import Argument, Envelope, Verdict
from ..providers.pricing import CostLedger
from ..tracing.recorder import TraceRecorder
from .base import BasePattern, PatternResult

_JUDGE_INSTRUCTIONS = (
    "You are the judge. Decide which side argued better. Respond with JSON only: "
    '{"winner": "pro" | "con", "reasoning": "<one short paragraph>"}'
)


def parse_verdict(text: str) -> Verdict:
    """Best-effort extraction of a judge verdict from model text."""
    candidate = text.strip()
    start, end = candidate.find("{"), candidate.rfind("}")
    if start != -1 and end > start:
        candidate = candidate[start : end + 1]
    try:
        data = json.loads(candidate)
        winner = str(data["winner"]).lower()
        reasoning = str(data.get("reasoning", "")).strip()
        if winner not in {"pro", "con"}:
            raise ValueError(winner)
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return Verdict(winner="undecided", reasoning=text.strip())
    return Verdict(winner=winner, reasoning=reasoning or text.strip())


class Debate(BasePattern):
    """Adversarial refinement: pro vs con for N rounds, then a judge verdict."""

    name: ClassVar[str] = "debate"

    def __init__(
        self,
        *,
        proponent: Agent,
        opponent: Agent,
        judge: Agent,
        rounds: int = 2,
        bus: Bus,
        recorder: TraceRecorder,
        ledger: CostLedger,
    ) -> None:
        super().__init__(bus=bus, recorder=recorder, ledger=ledger)
        if rounds < 1:
            raise ValueError("debate requires at least one round")
        self._pro = proponent
        self._con = opponent
        self._judge = judge
        self._rounds = rounds

    def _debater_prompt(
        self, task: str, position: str, round_number: int, transcript: list[tuple[str, str]]
    ) -> str:
        history = "\n\n".join(f"[{speaker}] {text}" for speaker, text in transcript)
        history_block = f"\n\nDebate so far:\n{history}" if history else ""
        return (
            f"Motion: {task}\n"
            f"You argue the {position.upper()} side. This is round {round_number} of "
            f"{self._rounds}. Make your strongest case; rebut the other side where "
            f"possible.{history_block}"
        )

    async def run(self, task: str) -> PatternResult:
        with self._recorder.span("run", self.name, task=task, rounds=self._rounds):
            transcript: list[tuple[str, str]] = []
            for round_number in range(1, self._rounds + 1):
                with self._recorder.span("step", f"round-{round_number}"):
                    for position, agent in (("pro", self._pro), ("con", self._con)):
                        text = await agent.respond(
                            self._debater_prompt(task, position, round_number, transcript)
                        )
                        transcript.append((position, text))
                        await self._bus.send(
                            Envelope(
                                sender=agent.name,
                                recipient=self._judge.name,
                                message=Argument(
                                    position=position,
                                    round=round_number,
                                    content=text,
                                ),
                            )
                        )
            # The judge consumes the typed transcript from its own mailbox.
            heard: list[Argument] = []
            for _ in range(2 * self._rounds):
                envelope = await self._bus.receive(self._judge.name)
                if isinstance(envelope.message, Argument):
                    heard.append(envelope.message)
            with self._recorder.span("step", "verdict"):
                arguments = "\n\n".join(
                    f"[round {a.round} | {a.position}] {a.content}" for a in heard
                )
                verdict_text = await self._judge.respond(
                    f"Motion: {task}\n\n{arguments}\n\n{_JUDGE_INSTRUCTIONS}"
                )
            verdict = parse_verdict(verdict_text)
            return self._result(
                task,
                "ok",
                verdict.reasoning,
                winner=verdict.winner,
                rounds=self._rounds,
                arguments=len(heard),
            )
