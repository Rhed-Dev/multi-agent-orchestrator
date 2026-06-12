"""Trace recorder: contextvar-nested spans with JSONL persistence.

Nesting uses a :mod:`contextvars` variable rather than explicit parent
arguments: opening a span inside another span's ``with`` block — even across
``await`` points, and inside ``asyncio.create_task`` children (which inherit a
context snapshot) — parents it automatically. That is what keeps pattern code
free of tracing plumbing.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from ..ids import new_id
from .spans import Span, SpanKind

#: Module-level so concurrent tasks each see their own snapshot of "current span".
_CURRENT_SPAN: ContextVar[str | None] = ContextVar("mao_current_span", default=None)

#: Listener signature: phase is "start" or "end".
EventListener = Callable[[str, Span], None]


class TraceRecorder:
    """Collects spans for one run; optionally persists them and emits events."""

    def __init__(
        self,
        run_id: str | None = None,
        sink_dir: Path | None = None,
        listener: EventListener | None = None,
    ) -> None:
        self.run_id = run_id or new_id()
        self._spans: dict[str, Span] = {}
        self._order: list[str] = []
        self._listener = listener
        self._sink_path: Path | None = None
        if sink_dir is not None:
            sink_dir.mkdir(parents=True, exist_ok=True)
            self._sink_path = sink_dir / f"{self.run_id}.jsonl"

    @property
    def sink_path(self) -> Path | None:
        return self._sink_path

    @contextmanager
    def span(self, kind: SpanKind, name: str, **attrs: Any) -> Iterator[Span]:
        """Open a span; status/end time/persistence are handled on exit."""
        parent_id = _CURRENT_SPAN.get()
        if parent_id is not None and parent_id not in self._spans:
            parent_id = None  # foreign recorder's span leaked into this context
        span = Span(
            run_id=self.run_id,
            parent_id=parent_id,
            kind=kind,
            name=name,
            started_at=time.time(),
            attrs=dict(attrs),
        )
        self._spans[span.id] = span
        self._order.append(span.id)
        self._notify("start", span)
        token = _CURRENT_SPAN.set(span.id)
        try:
            yield span
            span.status = "ok"
        except BaseException as exc:
            span.status = "error"
            span.attrs.setdefault("error", repr(exc))
            raise
        finally:
            _CURRENT_SPAN.reset(token)
            span.ended_at = time.time()
            self._persist(span)
            self._notify("end", span)

    def spans(self) -> list[Span]:
        """All spans in start order."""
        return [self._spans[span_id] for span_id in self._order]

    def tree(self) -> list[dict[str, Any]]:
        """Spans nested as ``{...span fields, children: [...]}`` root list."""
        nodes: dict[str, dict[str, Any]] = {}
        roots: list[dict[str, Any]] = []
        for span in self.spans():
            node = span.model_dump(mode="json")
            node["duration_ms"] = span.duration_ms
            node["children"] = []
            nodes[span.id] = node
        for span in self.spans():
            node = nodes[span.id]
            parent = nodes.get(span.parent_id) if span.parent_id else None
            if parent is None:
                roots.append(node)
            else:
                parent["children"].append(node)
        return roots

    def _persist(self, span: Span) -> None:
        if self._sink_path is None:
            return
        with self._sink_path.open("a", encoding="utf-8") as handle:
            handle.write(span.model_dump_json() + "\n")

    def _notify(self, phase: str, span: Span) -> None:
        if self._listener is not None:
            self._listener(phase, span)
