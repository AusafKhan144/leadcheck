"""Pick an agent backend by name. Used by the CLI and the eval runner."""

from __future__ import annotations

from .agent import DEFAULT_MODEL, AgentBackend, LeadAgent, VerdictCache
from .trace import Tracer

BACKENDS = ("api", "claude-code")


def make_agent(backend: str, model: str = DEFAULT_MODEL, effort: str = "low",
               cache: VerdictCache | None = None, tracer: Tracer | None = None) -> AgentBackend:
    if backend == "api":
        return LeadAgent(model=model, effort=effort, cache=cache, tracer=tracer)
    if backend == "claude-code":
        from .claude_code import ClaudeCodeAgent

        return ClaudeCodeAgent(model=model, effort=effort, cache=cache, tracer=tracer)
    raise ValueError(f"unknown backend {backend!r}; choose from {BACKENDS}")
