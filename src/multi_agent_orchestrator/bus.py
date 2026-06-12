"""Message bus protocol and the default in-process implementation.

The bus is mailbox-style: every recipient name owns a FIFO queue. Senders
``send`` an :class:`~multi_agent_orchestrator.messages.Envelope`; recipients
``receive`` from their own mailbox, optionally with a timeout.

Two implementations exist behind the same :class:`Bus` protocol:

* :class:`InMemoryBus` (here) — bounded ``asyncio.Queue`` per recipient.
  Bounded queues give natural backpressure: a producer that outruns its
  consumer blocks in ``send`` instead of growing memory without limit.
* ``RedisBus`` (``redis_bus`` module) — the same semantics over Redis lists,
  for running agents in separate processes.
"""

from __future__ import annotations

import asyncio
from typing import Protocol

from .messages import Envelope


class BusError(Exception):
    """Base class for bus failures."""


class BusTimeoutError(BusError):
    """Raised when ``receive`` waits longer than the caller's timeout."""


class Bus(Protocol):
    """Point-to-point message transport between named agents."""

    async def send(self, envelope: Envelope) -> None:
        """Deliver an envelope to its recipient's mailbox (may block when full)."""
        ...

    async def receive(self, recipient: str, timeout: float | None = None) -> Envelope:
        """Take the next envelope for ``recipient``; raise BusTimeoutError on timeout."""
        ...

    async def close(self) -> None:
        """Release transport resources."""
        ...


class InMemoryBus:
    """Asyncio-queue bus for single-process orchestration.

    Args:
        maxsize: per-mailbox capacity. ``send`` blocks (backpressure) once a
            mailbox holds this many undelivered envelopes.
    """

    def __init__(self, maxsize: int = 64) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self._maxsize = maxsize
        self._queues: dict[str, asyncio.Queue[Envelope]] = {}

    def _mailbox(self, recipient: str) -> asyncio.Queue[Envelope]:
        queue = self._queues.get(recipient)
        if queue is None:
            queue = asyncio.Queue(maxsize=self._maxsize)
            self._queues[recipient] = queue
        return queue

    def pending(self, recipient: str) -> int:
        """Number of undelivered envelopes waiting for ``recipient``."""
        queue = self._queues.get(recipient)
        return 0 if queue is None else queue.qsize()

    async def send(self, envelope: Envelope) -> None:
        await self._mailbox(envelope.recipient).put(envelope)

    async def receive(self, recipient: str, timeout: float | None = None) -> Envelope:
        queue = self._mailbox(recipient)
        if timeout is None:
            return await queue.get()
        try:
            return await asyncio.wait_for(queue.get(), timeout)
        except TimeoutError as exc:
            raise BusTimeoutError(
                f"no message for {recipient!r} within {timeout:.3f}s"
            ) from exc

    async def close(self) -> None:
        self._queues.clear()
