"""claude-code backend: runs on the local Claude Code login (subscription), no API key.

Transport, in order:
  1. claude-agent-sdk (drives the local `claude` install and its existing login)
  2. `claude -p --output-format json` subprocess, if the SDK is missing or errors

The boundary matches the api backend: the same ambiguous rows, the same record, and
the same four deterministic tool results, which here are computed by our code up front.
The model gets no tools (built-ins off, no MCP, no settings/CLAUDE.md, one turn) and must
reply with one JSON object. That object is validated with the same AgentVerdict model.
Invalid output gets one retry with the validation error; then the row goes to a human.

For local/demo use. It runs on a personal Claude Code subscription login.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable

from pydantic import ValidationError

from .agent import (
    DEFAULT_MODEL, GUIDANCE, PROMPT_VERSION, AgentBackend, AgentResult, VerdictCache,
    run_tool, short,
)
from .models import AgentVerdict, Row
from .state import BatchState
from .trace import Tracer

CC_PROMPT_VERSION = f"{PROMPT_VERSION}-cc1"

CC_SYSTEM_PROMPT = GUIDANCE + """\
You cannot see LinkedIn. You judge plausibility, not truth. You have no tools: the
deterministic tool results you need are already included in the message. Reply with
exactly one JSON object and nothing else (no prose, no code fences), with these keys:
  "status": "ok" | "fixed" | "flagged"
  "issues": [] or ["slug_mismatch"] or ["slug_shifted"]
  "confidence": number from 0 to 1
  "proposed_linkedin_url": string
  "reason": string
Rules:
- status "ok": slug plausibly belongs to this person; issues [].
- status "flagged" with ["slug_mismatch"]: slug belongs to someone else.
- status "flagged" with ["slug_shifted"]: slug belongs to another row in this batch.
  If that row's correct slug is visible and clearly this person's, also give it as
  proposed_linkedin_url (https://www.linkedin.com/in/<slug>/) and use status "fixed".
- status "flagged" with issues []: you are unsure either way. A human will review it.
  Use this instead of guessing. Only list "slug_mismatch" when you believe the slug
  belongs to a different person; your issues must agree with your reason.
- proposed_linkedin_url is "" when you have no fix.
confidence is your probability that the verdict is correct. Below 0.7 means a human
should look; be honest about that. Keep reason to one sentence.
"""

# Turn off everything the model could act with, and everything that would pull in the
# user's own Claude Code configuration (CLAUDE.md, hooks, MCP servers).
CLI_ISOLATION_FLAGS = [
    "--tools", "",
    "--setting-sources", "",
    "--strict-mcp-config",
    "--max-turns", "1",
    "--no-session-persistence",
]

CliRunner = Callable[[list[str], str, float], "subprocess.CompletedProcess[str]"]


class TransportError(RuntimeError):
    pass


def _default_cli_runner(cmd: list[str], stdin: str, timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout)


def _load_sdk_query() -> Callable[..., Any] | None:
    try:
        from claude_agent_sdk import query
    except ImportError:
        return None
    return query


def parse_verdict(text: str) -> tuple[AgentVerdict | None, str | None]:
    """Parse one JSON object from model text and validate it. Returns (verdict, error)."""
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        data = json.loads(s)
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start == -1 or end <= start:
            return None, "response did not contain a JSON object"
        try:
            data = json.loads(s[start:end + 1])
        except json.JSONDecodeError as e:
            return None, f"invalid JSON: {e}"
    if not isinstance(data, dict):
        return None, "JSON was not an object"
    try:
        return AgentVerdict.model_validate(data), None
    except ValidationError as e:
        return None, f"schema validation failed: {e}"


class ClaudeCodeAgent(AgentBackend):
    """claude-code backend. Same decide() contract as LeadAgent."""

    name = "claude-code"
    prompt_version = CC_PROMPT_VERSION

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low",
                 cache: VerdictCache | None = None, tracer: Tracer | None = None,
                 sdk_query: Callable[..., Any] | None = None,
                 cli_runner: CliRunner | None = None,
                 use_sdk: bool = True, cli_path: str = "claude", timeout: float = 180.0):
        super().__init__(model=model, effort=effort, cache=cache, tracer=tracer)
        self._sdk_query = (sdk_query or _load_sdk_query()) if use_sdk else None
        self._sdk_disabled: str | None = None if self._sdk_query else "claude-agent-sdk not installed"
        self._cli_runner = cli_runner or _default_cli_runner
        self.cli_path = cli_path
        self.timeout = timeout
        self._workdir = tempfile.mkdtemp(prefix="leadcheck-cc-")  # empty cwd: no project context
        self.transport_counts = {"sdk": 0, "cli": 0}

    # -- context: the same four tool results the api backend's model would ask for --

    def _tool_context(self, row: Row, record: dict, state: BatchState) -> list[dict]:
        slug = record["linkedin_slug"]
        first = row.full_name.split()[0] if row.full_name.split() else ""
        calls = [
            ("name_slug_similarity", {"full_name": row.full_name, "slug": slug}),
            ("nickname_variants", {"first_name": first}),
            ("find_rows_matching_slug", {"slug": slug}),
            ("email_domain_matches_company", {"email": row.email, "company": row.company,
                                              "company_domain": row.company_domain}),
        ]
        out = []
        for name, args in calls:
            try:
                result = run_tool(name, args, row, state)
            except Exception as e:
                result = {"error": str(e)}
            content = json.dumps(result, ensure_ascii=False)
            out.append({"tool": name, "input": args, "output": result})
            self.tracer.event("tool_call", row.id,
                              f"→ {name}({', '.join(f'{k}={v!r}' for k, v in args.items())}) = {short(content)}",
                              tool=name, input=args, output=content, turn=0,
                              precomputed=True, backend=self.name)
        return out

    def _decide(self, row: Row, record: dict, state: BatchState) -> AgentResult:
        res = AgentResult(verdict=None)
        tools = self._tool_context(row, record, state)
        res.tool_calls = [{"name": t["tool"], "input": t["input"], "output": t["output"]} for t in tools]
        prompt = (
            "Review this lead record:\n" + json.dumps(record, ensure_ascii=False, indent=2)
            + "\n\nDeterministic tool results (computed for you):\n"
            + json.dumps(tools, ensure_ascii=False, indent=2)
            + "\n\nReply with the JSON object only."
        )

        attempt_prompt = prompt
        last_error = None
        for attempt in (1, 2):
            res.turns = attempt
            try:
                text = self._complete(attempt_prompt, res)
            except TransportError as e:
                res.error = str(e)
                return res
            verdict, err = parse_verdict(text)
            if verdict:
                res.verdict = verdict
                return res
            last_error = err
            self.tracer.event("agent_retry", row.id, f"invalid output ({short(err, 90)}); retrying once",
                              backend=self.name, transport=res.transport, attempt=attempt,
                              error=err, output=text[:2000])
            attempt_prompt = (
                prompt + "\n\nYour previous reply was:\n" + text[:4000]
                + f"\n\nIt was rejected: {err}\n"
                "Reply again with exactly one JSON object matching the required keys."
            )
        res.error = f"invalid output after retry: {last_error}"
        return res

    # -- transports ------------------------------------------------------------

    def _complete(self, prompt: str, res: AgentResult) -> str:
        if self._sdk_query and not self._sdk_disabled:
            try:
                text, usage = asyncio.run(self._sdk_complete(prompt))
                res.transport = "sdk"
                self.transport_counts["sdk"] += 1
                self._add_usage(res, *usage)
                return text
            except Exception as e:
                # Fall back for the rest of the run; one failure is enough to stop paying
                # the SDK start-up cost on every row.
                self._sdk_disabled = f"{type(e).__name__}: {e}"
                self.tracer.event("agent_fallback", None,
                                  f"claude-agent-sdk failed ({short(self._sdk_disabled, 90)}); "
                                  "falling back to `claude -p`",
                                  backend=self.name, error=self._sdk_disabled)
        text, usage = self._cli_complete(prompt)
        res.transport = "cli"
        self.transport_counts["cli"] += 1
        self._add_usage(res, *usage)
        return text

    def _sdk_options(self) -> Any:
        from claude_agent_sdk import ClaudeAgentOptions

        return ClaudeAgentOptions(
            system_prompt=CC_SYSTEM_PROMPT,
            tools=[],                      # no built-in tools
            mcp_servers={},
            strict_mcp_config=True,        # no MCP servers from user config
            setting_sources=[],            # no user/project settings, hooks or CLAUDE.md
            max_turns=1,
            model=self.model,
            effort=self.effort,
            cwd=self._workdir,
            extra_args={"no-session-persistence": None},
        )

    async def _sdk_complete(self, prompt: str) -> tuple[str, tuple[int, int]]:
        from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

        texts: list[str] = []
        result = None
        async for msg in self._sdk_query(prompt=prompt, options=self._sdk_options()):
            if isinstance(msg, AssistantMessage):
                if msg.error:
                    raise TransportError(f"Claude Code reported {msg.error}")
                texts.extend(b.text for b in msg.content if isinstance(b, TextBlock))
            elif isinstance(msg, ResultMessage):
                result = msg
        if result is None:
            raise TransportError("no result message from Claude Code")
        if result.is_error:
            detail = "; ".join(result.errors or []) or result.result or result.subtype
            raise TransportError(f"Claude Code returned an error: {detail}")
        return (result.result or "".join(texts)), _usage(result.usage)

    def _cli_complete(self, prompt: str) -> tuple[str, tuple[int, int]]:
        exe = shutil.which(self.cli_path) or self.cli_path
        cmd = [exe, "-p", "--output-format", "json", "--system-prompt", CC_SYSTEM_PROMPT,
               *CLI_ISOLATION_FLAGS]
        if self.model:
            cmd += ["--model", self.model]
        if self.effort:
            cmd += ["--effort", self.effort]
        try:
            proc = self._cli_runner(cmd, prompt, self.timeout)
        except FileNotFoundError:
            raise TransportError("`claude` CLI not found; install Claude Code and log in")
        except subprocess.TimeoutExpired:
            raise TransportError(f"`claude -p` timed out after {self.timeout:.0f}s")
        try:
            data = json.loads(proc.stdout)
        except (json.JSONDecodeError, TypeError):
            tail = (proc.stderr or proc.stdout or "").strip()[-300:]
            raise TransportError(f"`claude -p` exited {proc.returncode} without JSON: {tail}")
        if data.get("is_error") or proc.returncode != 0:
            raise TransportError(f"`claude -p` error: {data.get('result') or data.get('subtype') or proc.returncode}")
        return str(data.get("result") or ""), _usage(data.get("usage"))

    def cost_usd(self) -> float | None:
        return None  # subscription login: no per-token bill to report


def _usage(u: dict | None) -> tuple[int, int]:
    u = u or {}
    inp = (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) \
        + (u.get("cache_creation_input_tokens") or 0)
    return int(inp), int(u.get("output_tokens") or 0)
