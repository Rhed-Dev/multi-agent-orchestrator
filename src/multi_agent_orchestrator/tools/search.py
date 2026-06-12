"""Web search behind a backend protocol: deterministic fake + optional Brave.

The ``web_search`` tool never talks to the network directly — it formats
results from a :class:`SearchBackend`. Tests and the demo use
:class:`FakeSearch` (deterministic corpus lookup); setting
``BRAVE_SEARCH_API_KEY`` swaps in :class:`BraveSearch` without any change to
agents or patterns.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import httpx
from pydantic import Field

from ..messages import StrictModel
from .registry import Tool, ToolExecutionError, make_tool

BRAVE_BASE_URL = "https://api.search.brave.com/res/v1/web/search"


class SearchResult(StrictModel):
    title: str
    url: str
    snippet: str


class SearchBackend(Protocol):
    """Anything that can answer a text query with ranked results."""

    async def search(self, query: str, max_results: int) -> list[SearchResult]: ...


_DEFAULT_CORPUS: tuple[SearchResult, ...] = (
    SearchResult(
        title="Typed message protocols in multi-agent systems",
        url="https://example.org/agents/typed-messages",
        snippet=(
            "Schema-validated agent messages catch malformed handoffs at the boundary, "
            "unlike free-text chatter between agents."
        ),
    ),
    SearchResult(
        title="Supervisor pattern: retries, timeouts, and failover",
        url="https://example.org/agents/supervisor-pattern",
        snippet=(
            "A supervisor decomposes work, dispatches to workers, and reassigns timed-out "
            "subtasks to healthy workers under a bounded retry policy."
        ),
    ),
    SearchResult(
        title="Tracing LLM agent runs as span trees",
        url="https://example.org/observability/span-trees",
        snippet=(
            "Recording every agent step, model call, and tool call as nested spans makes "
            "token spend and latency attributable per agent."
        ),
    ),
    SearchResult(
        title="Deterministic testing of stochastic systems",
        url="https://example.org/testing/deterministic-fakes",
        snippet=(
            "Scriptable fake models let orchestration logic be asserted exactly: retry "
            "counts, round ordering, and cost accounting become reproducible."
        ),
    ),
)


class FakeSearch:
    """Deterministic backend: ranks a fixed corpus by naive term overlap."""

    def __init__(self, corpus: Sequence[SearchResult] | None = None) -> None:
        self._corpus = tuple(corpus) if corpus is not None else _DEFAULT_CORPUS

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        terms = {term for term in query.lower().split() if len(term) > 2}

        def score(result: SearchResult) -> int:
            haystack = f"{result.title} {result.snippet}".lower()
            return sum(1 for term in terms if term in haystack)

        ranked = sorted(self._corpus, key=score, reverse=True)
        return list(ranked[:max_results])


class BraveSearch:
    """Real backend over the Brave Search API (requires an API key)."""

    def __init__(
        self,
        api_key: str,
        timeout: float = 15.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        try:
            response = await self._client.get(
                BRAVE_BASE_URL,
                params={"q": query, "count": max_results},
                headers={"X-Subscription-Token": self._api_key},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ToolExecutionError(f"search request failed: {exc}") from exc
        data: dict[str, Any] = response.json()
        entries = (data.get("web") or {}).get("results") or []
        return [
            SearchResult(
                title=str(entry.get("title", "")),
                url=str(entry.get("url", "")),
                snippet=str(entry.get("description", "")),
            )
            for entry in entries[:max_results]
        ]


def search_backend_from_env(env: Mapping[str, str] | None = None) -> SearchBackend:
    source: Mapping[str, str] = env if env is not None else os.environ
    api_key = source.get("BRAVE_SEARCH_API_KEY", "").strip()
    if api_key:
        return BraveSearch(api_key)
    return FakeSearch()


class WebSearchArgs(StrictModel):
    query: str = Field(min_length=1, max_length=256)
    max_results: int = Field(default=3, ge=1, le=10)


def make_web_search_tool(backend: SearchBackend) -> Tool:
    async def _web_search(args: WebSearchArgs) -> str:
        results = await backend.search(args.query, args.max_results)
        if not results:
            return "No results."
        lines = []
        for index, result in enumerate(results, start=1):
            lines.append(f"{index}. {result.title} — {result.url}\n   {result.snippet}")
        return "\n".join(lines)

    return make_tool(
        name="web_search",
        description="Search the web and return the top results with titles, URLs, and snippets.",
        params_model=WebSearchArgs,
        handler=_web_search,
    )
