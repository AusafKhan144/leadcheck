"""Outputs: cleaned CSV and a markdown quality report."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from .models import Row
from .pipeline import RunResult

ROW_FIELDS = list(Row.model_fields)


def load_rows(path: Path) -> list[Row]:
    with path.open(newline="", encoding="utf-8") as f:
        return [Row.model_validate({k: (v or "") for k, v in r.items() if k}) for r in csv.DictReader(f)]


def write_cleaned_csv(result: RunResult, path: Path) -> None:
    by_id = {v.row_id: v for v in result.verdicts}
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(ROW_FIELDS + ["qa_status", "qa_issues", "qa_confidence", "qa_decided_by", "qa_reason"])
        for row in result.cleaned:
            v = by_id[row.id]
            w.writerow([getattr(row, k) for k in ROW_FIELDS] + [
                v.status, ";".join(sorted(v.issue_types(scored_only=False))),
                f"{v.confidence:.2f}", v.decided_by, v.reason,
            ])


def write_markdown_report(result: RunResult, path: Path, source: str) -> None:
    s = result.stats
    issue_counts = Counter(t for v in result.verdicts for t in v.issue_types(scored_only=False))
    lines = [
        f"# Lead quality report: `{source}`",
        "",
        f"Mode: **{result.mode}**"
        + (f" · backend `{s['backend']}` · model `{s['model']}` (effort {s['effort']})"
           if "model" in s else ""),
        "",
        "| Rows | OK | Fixed | Flagged for a human | Sent to agent | Time |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {s['rows']} | {s['ok']} | {s['fixed']} | {s['flagged']} | "
        f"{s['ambiguous_rows'] if result.mode == 'agent' else 0} | {s['seconds']}s |",
        "",
    ]
    if "input_tokens" in s:
        if s.get("cost_usd") is not None:
            cost = f"${s['cost_usd']:.4f}"
        elif s.get("backend") == "claude-code":
            cost = "n/a (Claude Code subscription login)"
        else:
            cost = "n/a"
        lines += [f"Tokens: {s['input_tokens']:,} in / {s['output_tokens']:,} out · cost {cost}", ""]
        if s.get("transport_counts"):
            tc = s["transport_counts"]
            lines += [f"Claude Code transport: {tc.get('sdk', 0)} via claude-agent-sdk, "
                      f"{tc.get('cli', 0)} via `claude -p`", ""]

    lines += ["## Issues found", "", "| Issue | Rows |", "|---|---:|"]
    lines += [f"| {k} | {n} |" for k, n in issue_counts.most_common()] or ["| none | 0 |"]

    def table(status: str, title: str) -> list[str]:
        vs = [v for v in result.verdicts if v.status == status]
        if not vs:
            return []
        out = ["", f"## {title}", "", "| Row | Issues | By | Detail |", "|---|---|---|---|"]
        for v in vs:
            detail = v.reason.replace("|", "\\|")
            out.append(f"| {v.row_id} | {', '.join(sorted(v.issue_types(False)))} | {v.decided_by} | {detail} |")
        return out

    lines += table("flagged", "Flagged for human review")
    lines += table("fixed", "Fixed automatically")
    lines += [
        "",
        "---",
        "Limits: leadcheck does not fetch LinkedIn. It checks whether the data is *plausible*,",
        "not whether it is *true*.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
