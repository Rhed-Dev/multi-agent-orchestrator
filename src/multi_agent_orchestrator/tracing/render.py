"""Pretty-printing and loading of trace span trees."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .spans import Span


def load_spans(path: Path) -> list[Span]:
    """Load spans back from a JSONL trace file."""
    spans: list[Span] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                spans.append(Span.model_validate_json(line))
    return spans


def _label(span: Span) -> str:
    duration = span.duration_ms
    timing = f"{duration:.1f}ms" if duration is not None else "…"
    parts = [f"{span.kind}:{span.name}", f"[{span.status}]", timing]
    input_tokens = span.attrs.get("input_tokens")
    output_tokens = span.attrs.get("output_tokens")
    if input_tokens is not None or output_tokens is not None:
        parts.append(f"tok={input_tokens or 0}/{output_tokens or 0}")
    cost = span.attrs.get("cost_usd")
    if cost is not None:
        parts.append(f"${cost}")
    if span.attrs.get("attempts"):
        parts.append(f"attempts={span.attrs['attempts']}")
    if span.status == "error" and span.attrs.get("error"):
        parts.append(str(span.attrs["error"]))
    return "  ".join(parts)


def render_tree(spans: Sequence[Span]) -> str:
    """Render a flat span list as an ASCII tree, children in start order."""
    by_id = {span.id: span for span in spans}
    children: dict[str | None, list[Span]] = {}
    for span in spans:
        parent_id = span.parent_id if span.parent_id in by_id else None
        children.setdefault(parent_id, []).append(span)
    for bucket in children.values():
        bucket.sort(key=lambda s: s.started_at)

    lines: list[str] = []

    def walk(span: Span, prefix: str, is_last: bool, is_root: bool) -> None:
        if is_root:
            lines.append(_label(span))
            child_prefix = ""
        else:
            connector = "└── " if is_last else "├── "
            lines.append(prefix + connector + _label(span))
            child_prefix = prefix + ("    " if is_last else "│   ")
        kids = children.get(span.id, [])
        for index, kid in enumerate(kids):
            walk(kid, child_prefix, index == len(kids) - 1, is_root=False)

    roots = children.get(None, [])
    for index, root in enumerate(roots):
        walk(root, "", index == len(roots) - 1, is_root=True)
    return "\n".join(lines)
