"""Supervisor pattern: decompose, dispatch to workers, retry with failover.

The supervisor agent splits the task into subtasks (as a JSON array), then
dispatches each one over the bus to a worker loop. Delivery semantics:

* **Timeout** — each attempt has a deadline; if no matching ``WorkResult``
  arrives in time, the attempt is abandoned.
* **Retry with failover** — failed/timed-out attempts are re-dispatched up to
  ``RetryPolicy.max_attempts`` times, rotating to the next worker so a wedged
  worker cannot starve a subtask.
* **Attempt fencing** — a slow worker may answer *after* its attempt was
  abandoned. Results are matched on ``(subtask_id, attempt)``; stale results
  from superseded attempts are dropped instead of being mistaken for the
  current attempt's outcome.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from typing import ClassVar

from pydantic import Field

from ..agent import Agent, AgentError
from ..bus import Bus, BusTimeoutError
from ..messages import Envelope, StrictModel, TaskAssignment, WorkResult
from ..providers.base import ProviderError
from ..providers.pricing import CostLedger
from ..tools.registry import ToolError
from ..tracing.recorder import TraceRecorder
from .base import BasePattern, PatternResult

_DECOMPOSE_INSTRUCTIONS = (
    "Decompose the task into 2-5 independent subtasks. "
    'Respond with a JSON array of strings only, e.g. ["subtask one", "subtask two"].'
)


class RetryPolicy(StrictModel):
    """Bounds on how hard the supervisor pushes a failing subtask."""

    max_attempts: int = Field(default=3, ge=1, le=10)
    timeout_s: float = Field(default=30.0, gt=0)


def parse_subtasks(text: str, fallback: str) -> list[str]:
    """Parse a JSON array of subtasks; degrade to one subtask on bad output."""
    candidate = text.strip()
    start, end = candidate.find("["), candidate.rfind("]")
    if start != -1 and end > start:
        candidate = candidate[start : end + 1]
    try:
        data = json.loads(candidate)
        subtasks = [str(item).strip() for item in data if str(item).strip()]
    except (json.JSONDecodeError, TypeError):
        return [fallback]
    return subtasks or [fallback]


class Supervisor(BasePattern):
    """Decompose -> dispatch -> collect, under a timeout/retry/failover policy."""

    name: ClassVar[str] = "supervisor"

    def __init__(
        self,
        *,
        supervisor: Agent,
        workers: Sequence[Agent],
        policy: RetryPolicy | None = None,
        bus: Bus,
        recorder: TraceRecorder,
        ledger: CostLedger,
    ) -> None:
        super().__init__(bus=bus, recorder=recorder, ledger=ledger)
        if not workers:
            raise ValueError("supervisor requires at least one worker")
        self._supervisor = supervisor
        self._workers = list(workers)
        self._policy = policy or RetryPolicy()

    async def run(self, task: str) -> PatternResult:
        with self._recorder.span("run", self.name, task=task):
            with self._recorder.span("step", "decompose"):
                plan = await self._supervisor.respond(
                    f"Task: {task}\n\n{_DECOMPOSE_INSTRUCTIONS}"
                )
            subtasks = parse_subtasks(plan, fallback=task)

            worker_loops = [
                asyncio.create_task(self._worker_loop(worker)) for worker in self._workers
            ]
            try:
                results = [
                    await self._dispatch(index, subtask)
                    for index, subtask in enumerate(subtasks)
                ]
            finally:
                for loop in worker_loops:
                    loop.cancel()
                await asyncio.gather(*worker_loops, return_exceptions=True)

            all_ok = all(result.status == "ok" for result in results)
            with self._recorder.span("step", "aggregate"):
                report = "\n\n".join(
                    f"[{result.subtask_id} | {result.status}] "
                    f"{result.output or result.error}"
                    for result in results
                )
                final = await self._supervisor.respond(
                    f"Task: {task}\n\nWorker results:\n{report}\n\n"
                    "Combine the results into one final answer. Note any gaps caused "
                    "by failed subtasks."
                )
            return self._result(
                task,
                "ok" if all_ok else "failed",
                final,
                subtasks=subtasks,
                results=[result.model_dump() for result in results],
            )

    async def _worker_loop(self, worker: Agent) -> None:
        """Consume assignments for one worker; report ok/error results back."""
        while True:
            envelope = await self._bus.receive(worker.name)
            message = envelope.message
            if not isinstance(message, TaskAssignment):
                continue
            try:
                prompt = f"Subtask: {message.task}"
                if message.context:
                    prompt += f"\nContext: {message.context}"
                output = await worker.respond(prompt)
                result = WorkResult(
                    subtask_id=message.subtask_id,
                    attempt=message.attempt,
                    status="ok",
                    output=output,
                )
            except (ProviderError, ToolError, AgentError) as exc:
                result = WorkResult(
                    subtask_id=message.subtask_id,
                    attempt=message.attempt,
                    status="error",
                    error=str(exc),
                )
            await self._bus.send(
                Envelope(
                    sender=worker.name,
                    recipient=self._supervisor.name,
                    message=result,
                )
            )

    async def _dispatch(self, index: int, subtask: str) -> WorkResult:
        """Run one subtask to completion (or exhaustion) under the policy."""
        subtask_id = f"sub-{index}"
        with self._recorder.span("step", f"dispatch-{subtask_id}", subtask=subtask) as span:
            last_error = "no attempts made"
            for attempt in range(1, self._policy.max_attempts + 1):
                # Failover rotation: each retry goes to the next worker.
                worker = self._workers[(index + attempt - 1) % len(self._workers)]
                span.attrs["attempts"] = attempt
                span.attrs[f"attempt_{attempt}_worker"] = worker.name
                await self._bus.send(
                    Envelope(
                        sender=self._supervisor.name,
                        recipient=worker.name,
                        message=TaskAssignment(
                            task=subtask, subtask_id=subtask_id, attempt=attempt
                        ),
                    )
                )
                result = await self._await_result(subtask_id, attempt)
                if result is None:
                    last_error = f"attempt {attempt} timed out after {self._policy.timeout_s}s"
                    continue
                if result.status == "ok":
                    return result
                last_error = result.error or "worker reported an error"
            span.attrs["exhausted"] = True
            return WorkResult(
                subtask_id=subtask_id,
                attempt=self._policy.max_attempts,
                status="error",
                error=f"all {self._policy.max_attempts} attempts failed: {last_error}",
            )

    async def _await_result(self, subtask_id: str, attempt: int) -> WorkResult | None:
        """Wait for the matching WorkResult, fencing out stale attempts."""
        deadline = time.monotonic() + self._policy.timeout_s
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                envelope = await self._bus.receive(self._supervisor.name, timeout=remaining)
            except BusTimeoutError:
                return None
            message = envelope.message
            if (
                isinstance(message, WorkResult)
                and message.subtask_id == subtask_id
                and message.attempt == attempt
            ):
                return message
            # Stale result from a superseded attempt (or another subtask): drop it.
        return None
