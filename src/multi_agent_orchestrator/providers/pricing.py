"""Per-model pricing and per-agent cost accounting.

Costs are computed with :class:`~decimal.Decimal` — token prices are exact
decimal fractions of a dollar, and float arithmetic would accumulate rounding
error across the hundreds of completions a long run can make.
"""

from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from .base import TokenUsage

_MTOK = Decimal(1_000_000)


class ModelPricing(BaseModel):
    """USD per million tokens, split by direction."""

    model_config = ConfigDict(extra="forbid")

    input_per_mtok: Decimal
    output_per_mtok: Decimal


#: Static price table (USD per MTok). Unknown models cost zero rather than
#: failing the run — accounting must never take down orchestration.
PRICING: dict[str, ModelPricing] = {
    # OpenAI
    "gpt-4o": ModelPricing(input_per_mtok=Decimal("2.50"), output_per_mtok=Decimal("10.00")),
    "gpt-4o-mini": ModelPricing(input_per_mtok=Decimal("0.15"), output_per_mtok=Decimal("0.60")),
    # Anthropic
    "claude-opus-4-8": ModelPricing(
        input_per_mtok=Decimal("5.00"), output_per_mtok=Decimal("25.00")
    ),
    "claude-sonnet-4-6": ModelPricing(
        input_per_mtok=Decimal("3.00"), output_per_mtok=Decimal("15.00")
    ),
    "claude-haiku-4-5": ModelPricing(
        input_per_mtok=Decimal("1.00"), output_per_mtok=Decimal("5.00")
    ),
    # Deterministic test/demo model: priced non-zero so cost paths are exercised.
    "fake-turbo": ModelPricing(input_per_mtok=Decimal("1.00"), output_per_mtok=Decimal("2.00")),
}

ZERO = Decimal("0")


def cost_of(model: str, usage: TokenUsage) -> Decimal:
    """Exact USD cost of one completion; zero for unknown models."""
    pricing = PRICING.get(model)
    if pricing is None:
        return ZERO
    return (
        Decimal(usage.input_tokens) * pricing.input_per_mtok
        + Decimal(usage.output_tokens) * pricing.output_per_mtok
    ) / _MTOK


class AgentCost(BaseModel):
    """Accumulated spend for one agent within a run."""

    model_config = ConfigDict(extra="forbid")

    agent: str
    calls: int = 0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost: Decimal = ZERO


class CostLedger:
    """Per-run accumulator of token usage and USD cost, keyed by agent."""

    def __init__(self) -> None:
        self._by_agent: dict[str, AgentCost] = {}

    def record(self, agent: str, model: str, usage: TokenUsage) -> Decimal:
        """Record one completion and return its cost."""
        cost = cost_of(model, usage)
        entry = self._by_agent.setdefault(agent, AgentCost(agent=agent))
        entry.calls += 1
        entry.usage = entry.usage + usage
        entry.cost += cost
        return cost

    def by_agent(self) -> dict[str, AgentCost]:
        return {name: entry.model_copy(deep=True) for name, entry in self._by_agent.items()}

    @property
    def total_usage(self) -> TokenUsage:
        total = TokenUsage()
        for entry in self._by_agent.values():
            total = total + entry.usage
        return total

    @property
    def total_cost(self) -> Decimal:
        return sum((entry.cost for entry in self._by_agent.values()), ZERO)

    def summary_lines(self) -> list[str]:
        """Human-readable per-agent cost table (used by the demo CLI)."""
        lines = [f"{'agent':<14} {'calls':>5} {'in_tok':>8} {'out_tok':>8} {'usd':>12}"]
        for name in sorted(self._by_agent):
            entry = self._by_agent[name]
            lines.append(
                f"{name:<14} {entry.calls:>5} {entry.usage.input_tokens:>8}"
                f" {entry.usage.output_tokens:>8} {entry.cost:>12.6f}"
            )
        total = self.total_usage
        lines.append(
            f"{'TOTAL':<14} {sum(e.calls for e in self._by_agent.values()):>5}"
            f" {total.input_tokens:>8} {total.output_tokens:>8} {self.total_cost:>12.6f}"
        )
        return lines
