"""The LLM step, for the rows the rules can't settle.

Only ambiguous name-vs-slug rows reach this (nicknames, initials, transliteration,
compound surnames, near-miss names). Two interchangeable backends return the same
AgentVerdict:

- "api" (LeadAgent): a Claude Messages API tool loop. The model calls our tools, then
  must call submit_verdict, whose input is validated against a Pydantic schema. Forced
  tool_choice isn't used, because Opus 5.5 / Sonnet 5.5 reject it and the model is a config
  flag. Instead: tool_choice auto + strict schemas + one nudge if the model answers in
  prose. Needs ANTHROPIC_API_KEY.

- "claude-code" (ClaudeCodeAgent, in claude_code.py): runs on the local Claude Code
  login via claude-agent-sdk (CLI fallback). Our code computes the same tool results up
  front; the model gets no tools and answers with one JSON object.

Both share the cache, the trace events and the record the model sees.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anthropic
from pydantic import ValidationError

from .checks import domain_matches_company, match_name_handle
from .models import AgentVerdict, Row, SlugMatch
from .nicknames import nickname_variants
from .state import BatchState
from .trace import Tracer

DEFAULT_MODEL = "claude-haiku-5-5"
PROMPT_VERSION = "v3"  # v2: explicit "unsure" verdict; v3: examples not drawn from the eval set

# USD per million tokens (input, output). Haiku 5.5 price is for prompts up to 100K tokens.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}

# Domain guidance shared by both backends. Examples must never come from data/eval_set.csv
# (tests/test_prompt_leakage.py enforces this).
GUIDANCE = """\
You review B2B lead records for data-quality defects. Each record you see has a LinkedIn
profile slug that deterministic string checks could not confidently match or reject
against the person's name. Decide whether the slug plausibly belongs to this person.

Things that make a slug plausibly the same person: nicknames (Jim / James), initials
(hwalker for Helen Walker), transliteration and accents (Дмитрий -> dmitry, Zoë -> zoe),
name order (huang-lei for Lei Huang), compound or partial surnames, added middle names,
random hash suffixes (ellen-ross-7c1f02).

Things that make it a different person: a different given name that merely looks
similar (Eric vs Erica, Joan vs Joanna), a different surname that merely looks similar
(Castillo vs Castro), or a wrong initial (rmoore for Linda Moore).
A slug that clearly belongs to another row in the batch is a shifted join.

"""

SYSTEM_PROMPT = GUIDANCE + """\
You cannot see LinkedIn. You judge plausibility, not truth. Use the tools to gather
evidence, then call submit_verdict exactly once:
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


def _tool(name: str, description: str, props: dict[str, Any]) -> dict:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        },
    }


TOOLS = [
    _tool("name_slug_similarity",
          "Deterministic similarity between a full name and a LinkedIn slug or email local "
          "part. Returns score 0-1, kind (exact/initials/partial/none) and per-token detail.",
          {"full_name": {"type": "string"}, "slug": {"type": "string"}}),
    _tool("nickname_variants",
          "Look up formal forms and nicknames for an English given name. Absence from the "
          "table is not evidence of a mismatch.",
          {"first_name": {"type": "string"}}),
    _tool("find_rows_matching_slug",
          "Search this batch for other rows whose name plausibly owns a slug. Use it to "
          "detect shifted joins (this row's slug belonging to another row).",
          {"slug": {"type": "string"}}),
    _tool("email_domain_matches_company",
          "Check whether an email's domain belongs to the company.",
          {"email": {"type": "string"}, "company": {"type": "string"},
           "company_domain": {"type": "string"}}),
    _tool("submit_verdict",
          "Submit the final verdict for this row. Call exactly once, as the last step.",
          {
              "status": {"type": "string", "enum": ["ok", "fixed", "flagged"]},
              "issues": {"type": "array",
                         "items": {"type": "string", "enum": ["slug_mismatch", "slug_shifted"]}},
              "confidence": {"type": "number"},
              "proposed_linkedin_url": {"type": "string"},
              "reason": {"type": "string"},
          }),
]


def run_tool(name: str, args: dict, row: Row, state: BatchState) -> Any:
    """The deterministic tools. Same code whether the model calls them (api backend)
    or we call them up front (claude-code backend)."""
    if name == "name_slug_similarity":
        return match_name_handle(args["full_name"], args["slug"]).model_dump()
    if name == "nickname_variants":
        return nickname_variants(args["first_name"])
    if name == "find_rows_matching_slug":
        return {"rows": state.rows_matching_slug(args["slug"], exclude_id=row.id)}
    if name == "email_domain_matches_company":
        domain = args["email"].rpartition("@")[2]
        ok, detail = domain_matches_company(domain, args["company_domain"], args["company"])
        return {"matches": ok, "detail": detail}
    raise ValueError(f"unknown tool {name}")


@dataclass
class AgentResult:
    verdict: AgentVerdict | None
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    error: str | None = None
    tool_calls: list[dict] = field(default_factory=list)
    backend: str = ""
    transport: str | None = None   # claude-code only: "sdk" or "cli"


class VerdictCache:
    """Exact-key cache. Never semantic: two near-identical rows can be different people,
    which is exactly the bug class this tool exists to catch."""

    def __init__(self, directory: Path):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(payload: dict) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def get(self, key: str) -> AgentVerdict | None:
        p = self.dir / f"{key}.json"
        if p.exists():
            return AgentVerdict.model_validate_json(p.read_text())
        return None

    def put(self, key: str, verdict: AgentVerdict) -> None:
        (self.dir / f"{key}.json").write_text(verdict.model_dump_json())


class AgentBackend:
    """Shared plumbing: the record the model sees, the cache, token totals.

    Subclasses implement _decide(). The pipeline only talks to decide().
    """

    name = "base"
    prompt_version = PROMPT_VERSION

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low",
                 cache: VerdictCache | None = None, tracer: Tracer | None = None):
        self.model = model
        self.effort = effort
        self.cache = cache
        self.tracer = tracer or Tracer(console=False)
        self.total_input = 0
        self.total_output = 0

    @staticmethod
    def build_record(row: Row, slug: str, slug_match: SlugMatch, findings: list[str]) -> dict:
        return {
            "row_id": row.id, "full_name": row.full_name, "title": row.title,
            "company": row.company, "company_domain": row.company_domain,
            "email": row.email, "linkedin_slug": slug,
            "rule_check": slug_match.model_dump(), "other_findings": findings,
        }

    def decide(self, row: Row, slug: str, slug_match: SlugMatch, state: BatchState,
               findings: list[str]) -> AgentResult:
        record = self.build_record(row, slug, slug_match, findings)
        cache_key = None
        if self.cache:
            cache_key = VerdictCache.key({
                "backend": self.name, "v": self.prompt_version, "model": self.model,
                "effort": self.effort, "record": record, "batch": state.fingerprint(),
            })
            hit = self.cache.get(cache_key)
            if hit:
                self.tracer.event("cache_hit", row.id, "exact-key cache hit, skipping model call",
                                  backend=self.name)
                return AgentResult(verdict=hit, cached=True, backend=self.name)

        res = self._decide(row, record, state)
        res.backend = self.name
        if res.verdict and self.cache and cache_key:
            self.cache.put(cache_key, res.verdict)
        return res

    def _decide(self, row: Row, record: dict, state: BatchState) -> AgentResult:
        raise NotImplementedError

    def _add_usage(self, res: AgentResult, input_tokens: int, output_tokens: int) -> None:
        res.input_tokens += input_tokens
        res.output_tokens += output_tokens
        self.total_input += input_tokens
        self.total_output += output_tokens

    def cost_usd(self) -> float | None:
        p = PRICES.get(self.model)
        if not p:
            return None
        return (self.total_input * p[0] + self.total_output * p[1]) / 1_000_000


class LeadAgent(AgentBackend):
    """API backend: Claude Messages API tool loop (needs ANTHROPIC_API_KEY)."""

    name = "api"

    def __init__(self, client: Any = None, model: str = DEFAULT_MODEL, effort: str = "low",
                 max_turns: int = 6, cache: VerdictCache | None = None,
                 tracer: Tracer | None = None):
        super().__init__(model=model, effort=effort, cache=cache, tracer=tracer)
        self.client = client if client is not None else anthropic.Anthropic()
        self.max_turns = max_turns

    def _decide(self, row: Row, record: dict, state: BatchState) -> AgentResult:
        messages: list[dict] = [{
            "role": "user",
            "content": "Review this lead record:\n" + json.dumps(record, ensure_ascii=False, indent=2),
        }]
        res = AgentResult(verdict=None)
        nudged = False

        for turn in range(1, self.max_turns + 1):
            res.turns = turn
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                tool_choice={"type": "auto"},
                output_config={"effort": self.effort},
                messages=messages,
            )
            self._add_usage(res, resp.usage.input_tokens, resp.usage.output_tokens)

            if resp.stop_reason == "refusal":
                res.error = "model declined this request"
                break
            if resp.stop_reason == "max_tokens":
                res.error = "hit max_tokens before a verdict"
                break

            messages.append({"role": "assistant", "content": resp.content})
            tool_uses = [b for b in resp.content if b.type == "tool_use"]

            if not tool_uses:
                if nudged:
                    res.error = "model ended without calling submit_verdict"
                    break
                nudged = True
                self.tracer.event("agent_nudge", row.id, "no tool call; asking for submit_verdict",
                                  backend=self.name)
                messages.append({"role": "user",
                                 "content": "Call submit_verdict now with your decision."})
                continue

            results = []
            for tu in tool_uses:
                if tu.name == "submit_verdict":
                    try:
                        res.verdict = AgentVerdict.model_validate(tu.input)
                        results.append({"type": "tool_result", "tool_use_id": tu.id,
                                        "content": "recorded"})
                    except ValidationError as e:
                        results.append({"type": "tool_result", "tool_use_id": tu.id,
                                        "is_error": True, "content": f"Invalid verdict: {e}"})
                    continue
                try:
                    out = run_tool(tu.name, tu.input, row, state)
                    content, is_err = json.dumps(out, ensure_ascii=False), False
                except Exception as e:  # tool bugs go back to the model, not up the stack
                    content, is_err = f"Error: {e}", True
                res.tool_calls.append({"name": tu.name, "input": tu.input, "output": content})
                self.tracer.event("tool_call", row.id,
                                  f"→ {tu.name}({fmt_args(tu.input)}) = {short(content)}",
                                  tool=tu.name, input=tu.input, output=content, turn=turn,
                                  backend=self.name)
                results.append({"type": "tool_result", "tool_use_id": tu.id,
                                "content": content, **({"is_error": True} if is_err else {})})

            if res.verdict:
                break
            messages.append({"role": "user", "content": results})
        else:
            res.error = f"no verdict after {self.max_turns} turns"

        return res


def fmt_args(args: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())


def short(s: str, n: int = 110) -> str:
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"
