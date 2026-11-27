"""Pipeline: normalize -> deterministic checks -> batch reconcile -> agent (ambiguous only)
-> apply fixes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import anthropic

from .agent import AgentBackend
from .checks import (
    BASELINE_THRESHOLD, CLEAR_MATCH, CLEAR_MISMATCH, clean_ws, domain_matches_company,
    fix_name_case, is_role_email, match_name_handle, parse_email, parse_linkedin,
)
from .models import Issue, IssueType, Row, SlugMatch, Verdict
from .reconcile import reconcile
from .state import BatchState
from .trace import Tracer

AUTO_APPLY = {IssueType.FORMATTING, IssueType.SLUG_SHIFTED, IssueType.EMAIL_SHIFTED}
# Formatting fixes happen during normalization, so their Issue carries this marker
# instead of a replacement value.
ALREADY_APPLIED = "applied"
MIN_AGENT_CONFIDENCE = 0.7


@dataclass
class RunResult:
    verdicts: list[Verdict]
    cleaned: list[Row]
    state: BatchState
    mode: str
    stats: dict = field(default_factory=dict)


def _status(issues: list[Issue]) -> str:
    if not issues:
        return "ok"
    if all(i.type in AUTO_APPLY and i.fix is not None for i in issues):
        return "fixed"
    return "flagged"


def run(rows: list[Row], agent: AgentBackend | None = None, tracer: Tracer | None = None) -> RunResult:
    """Run the pipeline. agent=None means rules-only (the baseline).

    agent is either backend (api / claude-code); both return the same AgentResult.
    """
    tr = tracer or Tracer(console=False)
    mode = "agent" if agent else "rules-only"
    t0 = time.time()
    tr.event("run_start", None, f"{len(rows)} rows, mode={mode}"
             + (f", backend={agent.name}, model={agent.model}" if agent else ""), mode=mode,
             n_rows=len(rows), backend=agent.name if agent else None)

    state = BatchState()
    issues: dict[str, list[Issue]] = {r.id: [] for r in rows}
    slug_matches: dict[str, SlugMatch] = {}
    email_locals: dict[str, str] = {}
    cleaned: dict[str, Row] = {}

    # ---- 1. normalize + per-row deterministic checks ----------------------------------
    for raw in rows:
        rid = raw.id
        name = fix_name_case(raw.full_name)
        em = parse_email(raw.email)
        li = parse_linkedin(raw.linkedin_url)
        row = raw.model_copy(update={
            "full_name": name,
            "title": clean_ws(raw.title),
            "company": clean_ws(raw.company),
            "company_domain": raw.company_domain.strip().lower(),
            "email": em.canonical if em.valid else raw.email.strip(),
            "linkedin_url": li.canonical or raw.linkedin_url.strip(),
        })
        cleaned[rid] = row

        fmt = {f: (getattr(raw, f), getattr(row, f))
               for f in ("full_name", "email", "linkedin_url") if getattr(raw, f) != getattr(row, f)}
        if fmt:
            issues[rid].append(Issue(
                type=IssueType.FORMATTING, field=",".join(fmt),
                detail="; ".join(f"{f}: {a!r} -> {b!r}" for f, (a, b) in fmt.items()),
                fix=ALREADY_APPLIED))

        if not em.valid:
            issues[rid].append(Issue(
                type=IssueType.INVALID_EMAIL, field="email",
                detail=f"{raw.email.strip()!r} is not a valid address"
                + (f"; did you mean {em.suggestion}?" if em.suggestion else "")))
        elif is_role_email(em.local):
            issues[rid].append(Issue(type=IssueType.ROLE_EMAIL, field="email",
                                     detail=f"{em.local}@ is a shared inbox, not a person"))
        else:
            email_locals[rid] = em.local
            ok, why = domain_matches_company(em.domain, row.company_domain, row.company)
            if not ok:
                issues[rid].append(Issue(type=IssueType.EMAIL_DOMAIN_MISMATCH, field="email",
                                         detail=why))

        if li.error:
            issues[rid].append(Issue(type=IssueType.INVALID_LINKEDIN_URL, field="linkedin_url",
                                     detail=li.error))
        else:
            slug_matches[rid] = match_name_handle(name, li.slug)

        state.add(row, li.slug, em.canonical if em.valid else None)

        # duplicates (after normalization, so formatting variants collide)
        dup_of = None
        if em.valid and em.canonical in state.seen_emails:
            dup_of = state.seen_emails[em.canonical]
        elif li.canonical and li.canonical in state.seen_urls:
            dup_of = state.seen_urls[li.canonical]
        if dup_of:
            issues[rid].append(Issue(type=IssueType.DUPLICATE, field="row",
                                     detail=f"duplicate of row {dup_of}", fix=None))
        if em.valid:
            state.seen_emails.setdefault(em.canonical, rid)
        if li.canonical:
            state.seen_urls.setdefault(li.canonical, rid)

        sm = slug_matches.get(rid)
        tr.event("rules", rid,
                 f"{name!r}: slug {li.slug or '-'} {sm.score:.2f} {sm.kind}" if sm
                 else f"{name!r}: linkedin {li.error}",
                 issues=[i.type.value for i in issues[rid]],
                 slug_match=sm.model_dump() if sm else None)

    # ---- 2. batch reconcile (shifted joins) -------------------------------------------
    names = {rid: r.full_name for rid, r in cleaned.items()}
    for p in reconcile(names, dict(state.slugs)):
        if p.kind == "orphan":
            issues[p.row_id].append(Issue(type=IssueType.SLUG_MISMATCH, field="linkedin_url",
                                          detail=p.detail, decided_by="reconcile"))
        else:
            fix = cleaned[p.source_row].linkedin_url if p.kind == "shifted_fix" else None
            issues[p.row_id].append(Issue(type=IssueType.SLUG_SHIFTED, field="linkedin_url",
                                          detail=p.detail, fix=fix, decided_by="reconcile"))
        tr.event("reconcile", p.row_id, f"linkedin {p.kind}: {p.detail}", proposal=p.__dict__)

    for p in reconcile(names, email_locals):
        if p.kind == "orphan":
            issues[p.row_id].append(Issue(type=IssueType.EMAIL_NAME_MISMATCH, field="email",
                                          detail=p.detail, decided_by="reconcile"))
        else:
            fix = cleaned[p.source_row].email if p.kind == "shifted_fix" else None
            issues[p.row_id].append(Issue(type=IssueType.EMAIL_SHIFTED, field="email",
                                          detail=p.detail, fix=fix, decided_by="reconcile"))
        tr.event("reconcile", p.row_id, f"email {p.kind}: {p.detail}", proposal=p.__dict__)

    # ---- 3. ambiguous slugs: rules-only threshold, or the agent -----------------------
    ambiguous = [rid for rid, sm in slug_matches.items() if CLEAR_MISMATCH <= sm.score < CLEAR_MATCH]
    decided_by: dict[str, str] = {}
    confidence: dict[str, float] = {}
    reasons: dict[str, str] = {}
    backends: dict[str, str] = {}
    agent_errors = 0

    for rid in ambiguous:
        sm, row = slug_matches[rid], cleaned[rid]
        if agent is None:
            if sm.score < BASELINE_THRESHOLD:
                issues[rid].append(Issue(type=IssueType.SLUG_MISMATCH, field="linkedin_url",
                                         detail=f"score {sm.score:.2f} < {BASELINE_THRESHOLD} ({sm.detail})"))
            continue

        findings = [f"{i.type.value}: {i.detail}" for i in issues[rid]]
        tr.event("agent_start", rid,
                 f"ambiguous slug {state.slugs[rid]!r} ({sm.score:.2f} {sm.kind}) → agent [{agent.name}]",
                 backend=agent.name)
        try:
            res = agent.decide(row, state.slugs[rid], sm, state, findings)
        except anthropic.AuthenticationError:
            raise
        except anthropic.APIError as e:
            res = None
            err = f"{type(e).__name__}: {e}"
        else:
            err = res.error

        decided_by[rid] = "agent"
        backends[rid] = agent.name
        transport = getattr(res, "transport", None)
        if res is None or res.verdict is None:
            agent_errors += 1
            issues[rid].append(Issue(type=IssueType.NEEDS_REVIEW, field="linkedin_url",
                                     detail=f"agent could not decide ({err})", decided_by="agent"))
            confidence[rid] = 0.0
            reasons[rid] = f"agent error: {err}"
            tr.event("agent_error", rid, f"no verdict: {err}", error=err,
                     backend=agent.name, transport=transport)
            continue

        v = res.verdict
        confidence[rid], reasons[rid] = v.confidence, v.reason
        for t in v.issues:
            fix = v.proposed_linkedin_url or None
            if fix:
                fix = parse_linkedin(fix).canonical
            issues[rid].append(Issue(type=IssueType(t), field="linkedin_url", detail=v.reason,
                                     fix=fix if t == "slug_shifted" else None, decided_by="agent"))
        if v.confidence < MIN_AGENT_CONFIDENCE or (v.status == "flagged" and not v.issues):
            issues[rid].append(Issue(type=IssueType.NEEDS_REVIEW, field="linkedin_url",
                                     detail=f"agent confidence {v.confidence:.2f}: {v.reason}",
                                     decided_by="agent"))
        tr.event("agent_verdict", rid,
                 f"{v.status} {v.issues or ''} conf={v.confidence:.2f}"
                 f"{' (cached)' if res.cached else f' turns={res.turns}'}: {v.reason}",
                 verdict=v.model_dump(), turns=res.turns, cached=res.cached,
                 input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                 backend=agent.name, transport=transport)

    # ---- 4. verdicts + apply fixes ----------------------------------------------------
    verdicts, out_rows = [], []
    for raw in rows:
        rid = raw.id
        iss = issues[rid]
        by = decided_by.get(rid) or ("reconcile" if any(i.decided_by == "reconcile" for i in iss) else "rules")
        v = Verdict(row_id=rid, status=_status(iss), issues=iss,
                    confidence=confidence.get(rid, 1.0), decided_by=by, backend=backends.get(rid),
                    reason=reasons.get(rid) or "; ".join(i.detail for i in iss) or "all checks passed")
        verdicts.append(v)

        row = cleaned[rid]
        for i in iss:
            if i.type in AUTO_APPLY and i.fix and i.fix != ALREADY_APPLIED:
                row = row.model_copy(update={i.field: i.fix})
        out_rows.append(row)
        tr.event(f"{v.status}_verdict", rid,
                 f"{v.status.upper()} {sorted(v.issue_types(scored_only=False)) or ''} ({by})",
                 verdict=v.model_dump(mode="json"))

    counts = {s: sum(v.status == s for v in verdicts) for s in ("ok", "fixed", "flagged")}
    stats = {
        "mode": mode, "rows": len(rows), **counts,
        "ambiguous_rows": len(ambiguous), "agent_errors": agent_errors,
        "needs_review": sum(IssueType.NEEDS_REVIEW.value in v.issue_types(False) for v in verdicts),
        "seconds": round(time.time() - t0, 2),
    }
    if agent:
        stats.update(backend=agent.name, model=agent.model, effort=agent.effort,
                     input_tokens=agent.total_input, output_tokens=agent.total_output,
                     cost_usd=agent.cost_usd())
        if hasattr(agent, "transport_counts"):
            stats["transport_counts"] = dict(agent.transport_counts)
    tr.event("run_end", None,
             f"done in {stats['seconds']}s: {counts['ok']} ok, {counts['fixed']} fixed, "
             f"{counts['flagged']} flagged ({stats['ambiguous_rows']} ambiguous"
             + (f", ${stats['cost_usd']:.4f}" if agent and stats.get("cost_usd") is not None else "")
             + ")", stats=stats)
    return RunResult(verdicts, out_rows, state, mode, stats)
