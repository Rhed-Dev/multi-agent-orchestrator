"""Tool registry with schema-validated dispatch.

Tools are declared with a pydantic argument model. The registry derives the
JSON schema advertised to the model from that same model, and validates every
incoming call against it before the handler runs — the model can emit garbage
arguments, but garbage never reaches a handler.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar, cast

from pydantic import BaseModel, ValidationError

from ..providers.base import ToolSpec


class ToolError(Exception):
    """Base class for tool failures."""


class ToolNotFoundError(ToolError):
    """The requested tool is not registered (or not granted to the agent)."""


class ToolValidationError(ToolError):
    """The arguments did not validate against the tool's schema."""


class ToolExecutionError(ToolError):
    """The tool ran but failed (bad path, division by zero, backend error...)."""


@dataclass(frozen=True)
class Tool:
    """A named, described, schema'd, async-callable capability."""

    name: str
    description: str
    params_model: type[BaseModel]
    handler: Callable[[BaseModel], Awaitable[str]]

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.params_model.model_json_schema(),
        )


ParamsT = TypeVar("ParamsT", bound=BaseModel)


def make_tool(
    name: str,
    description: str,
    params_model: type[ParamsT],
    handler: Callable[[ParamsT], Awaitable[str]],
) -> Tool:
    """Build a Tool from a handler typed against its concrete params model."""

    async def _invoke(args: BaseModel) -> str:
        return await handler(cast(ParamsT, args))

    return Tool(name=name, description=description, params_model=params_model, handler=_invoke)


class ToolRegistry:
    """Lookup table plus the validate-then-execute call path."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolNotFoundError(f"unknown tool {name!r}") from exc

    def specs(self, names: Sequence[str] | None = None) -> list[ToolSpec]:
        """Schemas for the given tools (or all), in registration order."""
        if names is None:
            return [tool.spec() for tool in self._tools.values()]
        return [self.get(name).spec() for name in names]

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        """Validate ``arguments`` against the tool's model, then execute it."""
        tool = self.get(name)
        try:
            args = tool.params_model.model_validate(arguments)
        except ValidationError as exc:
            raise ToolValidationError(f"invalid arguments for {name!r}: {exc}") from exc
        try:
            return await tool.handler(args)
        except ToolError:
            raise
        except Exception as exc:  # tool sandboxing boundary
            raise ToolExecutionError(f"tool {name!r} failed: {exc}") from exc
