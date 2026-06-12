"""Tool registry, built-in tools, and the pluggable search backend."""

from .builtin import (
    CalculatorArgs,
    FileReadArgs,
    make_calculator_tool,
    make_file_read_tool,
)
from .registry import (
    Tool,
    ToolError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolRegistry,
    ToolValidationError,
    make_tool,
)
from .search import (
    BraveSearch,
    FakeSearch,
    SearchBackend,
    SearchResult,
    WebSearchArgs,
    make_web_search_tool,
    search_backend_from_env,
)

__all__ = [
    "BraveSearch",
    "CalculatorArgs",
    "FakeSearch",
    "FileReadArgs",
    "SearchBackend",
    "SearchResult",
    "Tool",
    "ToolError",
    "ToolExecutionError",
    "ToolNotFoundError",
    "ToolRegistry",
    "ToolValidationError",
    "WebSearchArgs",
    "make_calculator_tool",
    "make_file_read_tool",
    "make_tool",
    "make_web_search_tool",
    "search_backend_from_env",
]
