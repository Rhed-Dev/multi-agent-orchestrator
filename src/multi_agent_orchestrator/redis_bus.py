"""Redis-backed bus for multi-process deployments.

Implements the same :class:`~multi_agent_orchestrator.bus.Bus` protocol as the
in-process bus, so patterns are transport-agnostic.

Design note — lists, not pub/sub channels: Redis pub/sub is fire-and-forget
(a message published while a consumer is disconnected is gone). Mailboxes here
need queue semantics — a worker that restarts must still find its pending
``TaskAssignment``. ``LPUSH``/``BRPOP`` on a per-recipient list gives FIFO
delivery with messages parked durably until consumed, which matches the
in-process queue behaviour. The tradeoff: no fan-out broadcast, and
backpressure is advisory (Redis lists are unbounded) — acceptable because the
supervisor's retry policy already bounds outstanding work.
"""

from __future__ import annotations

import os

from redis.asyncio import Redis

from .bus import Bus, BusTimeoutError, InMemoryBus
from .messages import Envelope


class RedisBus:
    """Mailbox bus over Redis lists (``LPUSH`` / ``BRPOP``)."""

    def __init__(self, url: str = "redis://localhost:6379/0", namespace: str = "mao") -> None:
        self._redis: Redis = Redis.from_url(url)
        self._namespace = namespace

    def _key(self, recipient: str) -> str:
        return f"{self._namespace}:inbox:{recipient}"

    async def send(self, envelope: Envelope) -> None:
        await self._redis.lpush(  # type: ignore[misc]  # redis-py returns a sync/async union
            self._key(envelope.recipient), envelope.model_dump_json()
        )

    async def receive(self, recipient: str, timeout: float | None = None) -> Envelope:
        # BRPOP timeout=0 blocks indefinitely; Redis only supports second granularity.
        wait = 0 if timeout is None else max(1, round(timeout))
        item = await self._redis.brpop([self._key(recipient)], timeout=wait)  # type: ignore[misc]
        if item is None:
            raise BusTimeoutError(f"no message for {recipient!r} within {timeout}s")
        _key, raw = item
        return Envelope.model_validate_json(raw)

    async def close(self) -> None:
        await self._redis.aclose()


def bus_from_env(env: dict[str, str] | None = None) -> Bus:
    """Build a bus from the environment: RedisBus when REDIS_URL is set."""
    source = env if env is not None else dict(os.environ)
    url = source.get("REDIS_URL", "").strip()
    if url:
        return RedisBus(url)
    return InMemoryBus()
