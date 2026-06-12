"""Tool schema validation, sandboxing, and the safe calculator."""

from __future__ import annotations

import pytest

from multi_agent_orchestrator.tools import (
    FakeSearch,
    ToolExecutionError,
    ToolNotFoundError,
    ToolRegistry,
    ToolValidationError,
)


async def test_calculator_arithmetic(registry: ToolRegistry) -> None:
    assert await registry.call("calculator", {"expression": "2 + 3 * 4"}) == "14"
    assert await registry.call("calculator", {"expression": "(1 + 1) ** 3"}) == "8"
    assert await registry.call("calculator", {"expression": "7 / 2"}) == "3.5"


async def test_calculator_rejects_code_execution(registry: ToolRegistry) -> None:
    with pytest.raises(ToolExecutionError):
        await registry.call("calculator", {"expression": "__import__('os').getcwd()"})


async def test_calculator_division_by_zero(registry: ToolRegistry) -> None:
    with pytest.raises(ToolExecutionError):
        await registry.call("calculator", {"expression": "1 / 0"})


async def test_calculator_rejects_huge_exponents(registry: ToolRegistry) -> None:
    with pytest.raises(ToolExecutionError):
        await registry.call("calculator", {"expression": "9 ** 9999"})


async def test_validation_rejects_missing_required_arg(registry: ToolRegistry) -> None:
    with pytest.raises(ToolValidationError):
        await registry.call("calculator", {})


async def test_validation_rejects_unknown_extra_arg(registry: ToolRegistry) -> None:
    with pytest.raises(ToolValidationError):
        await registry.call("calculator", {"expression": "1+1", "mode": "unsafe"})


async def test_validation_rejects_out_of_range_arg(registry: ToolRegistry) -> None:
    with pytest.raises(ToolValidationError):
        await registry.call("web_search", {"query": "agents", "max_results": 0})


async def test_unknown_tool_raises(registry: ToolRegistry) -> None:
    with pytest.raises(ToolNotFoundError):
        await registry.call("rm_rf", {})


async def test_file_read_inside_sandbox(registry: ToolRegistry) -> None:
    content = await registry.call("file_read", {"path": "notes.txt"})
    assert content == "alpha beta gamma"


async def test_file_read_rejects_traversal(registry: ToolRegistry) -> None:
    with pytest.raises(ToolExecutionError, match="escapes the sandbox"):
        await registry.call("file_read", {"path": "../../etc/passwd"})


async def test_file_read_rejects_absolute_escape(registry: ToolRegistry) -> None:
    with pytest.raises(ToolExecutionError):
        await registry.call("file_read", {"path": "/etc/passwd"})


async def test_web_search_formats_fake_results(registry: ToolRegistry) -> None:
    output = await registry.call(
        "web_search", {"query": "supervisor retries timeout", "max_results": 2}
    )
    assert "1." in output and "2." in output
    assert "https://example.org" in output
    assert "Supervisor pattern" in output  # corpus ranking surfaces the relevant entry


async def test_fake_search_is_deterministic() -> None:
    backend = FakeSearch()
    first = await backend.search("typed messages", 3)
    second = await backend.search("typed messages", 3)
    assert first == second


def test_specs_expose_json_schema(registry: ToolRegistry) -> None:
    (spec,) = registry.specs(["calculator"])
    assert spec.name == "calculator"
    assert spec.parameters["type"] == "object"
    assert "expression" in spec.parameters["properties"]
    assert spec.parameters.get("additionalProperties") is False
