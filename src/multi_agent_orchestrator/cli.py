"""Command-line interface: demo, replay, serve.

* ``demo``   — run a pattern end-to-end (offline on FakeLLM by default) and
  print the final answer, the trace tree, and the per-agent cost table.
* ``replay`` — pretty-print a stored JSONL trace as a tree.
* ``serve``  — start the FastAPI service with uvicorn.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path

from .demo import DEFAULT_TASK, run_demo
from .tracing import load_spans, render_tree


def _cmd_demo(args: argparse.Namespace) -> int:
    result, recorder, ledger = asyncio.run(
        run_demo(pattern=args.pattern, task=args.task, rounds=args.rounds)
    )
    print(f"pattern : {result.pattern}")
    print(f"run id  : {result.run_id}")
    print(f"status  : {result.status}")
    print(f"task    : {result.task}")
    print()
    print("final answer")
    print("-" * 60)
    print(result.final_answer)
    print()
    print("trace")
    print("-" * 60)
    print(render_tree(recorder.spans()))
    print()
    print("cost")
    print("-" * 60)
    for line in ledger.summary_lines():
        print(line)
    if recorder.sink_path is not None:
        print()
        print(f"trace persisted to {recorder.sink_path}")
    return 0 if result.status == "ok" else 1


def _cmd_replay(args: argparse.Namespace) -> int:
    path = Path(args.trace)
    if not path.is_file():
        print(f"error: no trace file at {path}")
        return 2
    spans = load_spans(path)
    if not spans:
        print(f"error: {path} contains no spans")
        return 2
    print(f"run id : {spans[0].run_id}")
    print(f"spans  : {len(spans)}")
    print()
    print(render_tree(spans))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mao",
        description="Multi-Agent Orchestrator: typed agent workflows with full traces.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="run a pattern end-to-end (offline by default)")
    demo.add_argument(
        "--pattern",
        choices=("pipeline", "debate", "supervisor"),
        default="pipeline",
    )
    demo.add_argument("--task", default=DEFAULT_TASK)
    demo.add_argument("--rounds", type=int, default=2, help="debate rounds")
    demo.set_defaults(func=_cmd_demo)

    replay = subparsers.add_parser("replay", help="pretty-print a stored JSONL trace")
    replay.add_argument("trace", help="path to artifacts/traces/<run_id>.jsonl")
    replay.set_defaults(func=_cmd_replay)

    serve = subparsers.add_parser("serve", help="start the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
