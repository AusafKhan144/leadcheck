"""Pick an agent backend by name. Used by the CLI and the eval runner."""

from __future__ import annotations

import anthropic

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


NO_CREDENTIALS_HELP = (
    "The api backend needs Anthropic API credentials (ANTHROPIC_API_KEY). "
    "Use --backend claude-code to run on your local Claude Code login, "
    "or --no-agent for the rules-only baseline."
)


def is_missing_credentials(e: BaseException) -> bool:
    """True for 'no key at all' (the SDK raises TypeError before sending anything)
    and for a key the API rejects."""
    if isinstance(e, anthropic.AuthenticationError):
        return True
    return isinstance(e, TypeError) and "Could not resolve authentication method" in str(e)
