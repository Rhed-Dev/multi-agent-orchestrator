"""Coordination patterns: Pipeline, Debate, Supervisor."""

from .base import BasePattern, PatternResult
from .debate import Debate, parse_verdict
from .pipeline import Pipeline
from .supervisor import RetryPolicy, Supervisor, parse_subtasks

__all__ = [
    "BasePattern",
    "Debate",
    "PatternResult",
    "Pipeline",
    "RetryPolicy",
    "Supervisor",
    "parse_subtasks",
    "parse_verdict",
]
