"""Built-in tools: a safe calculator and a sandboxed file reader.

The calculator evaluates arithmetic via the ``ast`` module with an explicit
operator allowlist — no ``eval``, no names, no calls, so a hostile expression
cannot reach the interpreter. The file reader resolves every path inside a
fixed sandbox directory and rejects anything that escapes it.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from pathlib import Path

from pydantic import Field

from ..messages import StrictModel
from .registry import Tool, ToolExecutionError, make_tool

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_EXPONENT = 64.0


def _evaluate(node: ast.expr) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise ToolExecutionError(f"unsupported constant: {node.value!r}")
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        unary = _UNARY_OPS.get(type(node.op))
        if unary is None:
            raise ToolExecutionError("unsupported unary operator")
        return unary(_evaluate(node.operand))
    if isinstance(node, ast.BinOp):
        binary = _BINARY_OPS.get(type(node.op))
        if binary is None:
            raise ToolExecutionError("unsupported binary operator")
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ToolExecutionError("exponent too large")
        return binary(left, right)
    raise ToolExecutionError(f"unsupported expression element: {type(node).__name__}")


class CalculatorArgs(StrictModel):
    expression: str = Field(min_length=1, max_length=256, description="Arithmetic expression")


async def _calculator(args: CalculatorArgs) -> str:
    try:
        tree = ast.parse(args.expression, mode="eval")
    except SyntaxError as exc:
        raise ToolExecutionError(f"invalid expression: {exc.msg}") from exc
    try:
        result = _evaluate(tree.body)
    except ZeroDivisionError as exc:
        raise ToolExecutionError("division by zero") from exc
    if result == int(result):
        return str(int(result))
    return repr(result)


def make_calculator_tool() -> Tool:
    return make_tool(
        name="calculator",
        description="Evaluate an arithmetic expression (+, -, *, /, //, %, **, parentheses).",
        params_model=CalculatorArgs,
        handler=_calculator,
    )


class FileReadArgs(StrictModel):
    path: str = Field(min_length=1, description="Path relative to the sandbox directory")
    max_bytes: int = Field(
        default=8192, ge=1, le=1_000_000, description="Read at most this many bytes"
    )


def make_file_read_tool(workdir: Path) -> Tool:
    """File reader confined to ``workdir`` — traversal and absolute escapes are rejected."""
    sandbox = workdir.resolve()

    async def _file_read(args: FileReadArgs) -> str:
        candidate = (sandbox / args.path).resolve()
        if not candidate.is_relative_to(sandbox):
            raise ToolExecutionError(f"path {args.path!r} escapes the sandbox")
        if not candidate.is_file():
            raise ToolExecutionError(f"no such file in sandbox: {args.path!r}")
        data = candidate.read_bytes()[: args.max_bytes]
        return data.decode("utf-8", errors="replace")

    return make_tool(
        name="file_read",
        description=f"Read a UTF-8 text file from the sandboxed workdir ({sandbox.name}/).",
        params_model=FileReadArgs,
        handler=_file_read,
    )
