"""Bus delivery, isolation, timeout, backpressure, and serialization."""

from __future__ import annotations

import asyncio

import pytest

from multi_agent_orchestrator.bus import BusTimeoutError, InMemoryBus
from multi_agent_orchestrator.messages import Envelope, FinalAnswer, TaskAssignment


def _envelope(recipient: str, task: str) -> Envelope:
    return Envelope(sender="test", recipient=recipient, message=TaskAssignment(task=task))


async def test_fifo_delivery(bus: InMemoryBus) -> None:
    for index in range(3):
        await bus.send(_envelope("worker", f"task-{index}"))
    received = [await bus.receive("worker") for _ in range(3)]
    tasks = [env.message.task for env in received if isinstance(env.message, TaskAssignment)]
    assert tasks == ["task-0", "task-1", "task-2"]


async def test_mailboxes_are_isolated(bus: InMemoryBus) -> None:
    await bus.send(_envelope("alice", "for alice"))
    await bus.send(_envelope("bob", "for bob"))
    alice = await bus.receive("alice")
    assert alice.recipient == "alice"
    assert bus.pending("bob") == 1
    assert bus.pending("alice") == 0


async def test_receive_timeout_raises(bus: InMemoryBus) -> None:
    with pytest.raises(BusTimeoutError):
        await bus.receive("nobody", timeout=0.05)


async def test_backpressure_blocks_producer_until_consumed() -> None:
    bus = InMemoryBus(maxsize=1)
    await bus.send(_envelope("slow", "first"))

    blocked_send = asyncio.create_task(bus.send(_envelope("slow", "second")))
    await asyncio.sleep(0.02)
    assert not blocked_send.done(), "send should block while the mailbox is full"

    first = await bus.receive("slow")
    assert isinstance(first.message, TaskAssignment)
    await asyncio.wait_for(blocked_send, timeout=1.0)
    second = await bus.receive("slow")
    assert isinstance(second.message, TaskAssignment)
    assert second.message.task == "second"


async def test_envelope_json_roundtrip_preserves_message_type() -> None:
    """The Redis backend serializes envelopes; the discriminated union must survive."""
    original = Envelope(
        sender="writer",
        recipient="orchestrator",
        message=FinalAnswer(content="done"),
    )
    restored = Envelope.model_validate_json(original.model_dump_json())
    assert isinstance(restored.message, FinalAnswer)
    assert restored.message.content == "done"
    assert restored.id == original.id


def test_rejects_invalid_maxsize() -> None:
    with pytest.raises(ValueError):
        InMemoryBus(maxsize=0)
