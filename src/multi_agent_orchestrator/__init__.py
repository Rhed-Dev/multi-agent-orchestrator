"""multi-agent-orchestrator: typed agent-to-agent workflows with full traces."""

__version__ = "0.1.0"

from .agent import Agent, AgentError
from .bus import Bus, BusError, BusTimeoutError, InMemoryBus
from .messages import (
    AgentMessage,
    Argument,
    Critique,
    Envelope,
    FinalAnswer,
    FindingsReport,
    TaskAssignment,
    Verdict,
    WorkResult,
)
from .patterns import BasePattern, Debate, PatternResult, Pipeline, RetryPolicy, Supervisor

__all__ = [
    "Agent",
    "AgentError",
    "AgentMessage",
    "Argument",
    "BasePattern",
    "Bus",
    "BusError",
    "BusTimeoutError",
    "Critique",
    "Debate",
    "Envelope",
    "FinalAnswer",
    "FindingsReport",
    "InMemoryBus",
    "PatternResult",
    "Pipeline",
    "RetryPolicy",
    "Supervisor",
    "TaskAssignment",
    "Verdict",
    "WorkResult",
    "__version__",
]
