"""Score leadcheck against the labelled eval set.

    python evals/run_eval.py --mode baseline     # rules + reconcile only, no API calls
    python evals/run_eval.py --mode agent        # full pipeline
    python evals/run_eval.py --mode both

Whatever this prints is the number to quote.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leadcheck.agent import DEFAULT_MODEL, VerdictCache  # noqa: E402
from leadcheck.backends import BACKENDS, NO_CREDENTIALS_HELP, is_missing_credentials, make_agent  # noqa: E402
from leadcheck.models import SCORED_ISSUES, IssueType, Row  # noqa: E402
from leadcheck.pipeline import run  # noqa: E402
from leadcheck.trace import Tracer  # noqa: E402


def load_eval(path: Path):
    rows, expected, case_type = [], {}, {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(Row.model_validate(r))
            expected[r["id"]] = {t for t in r["expected_issues"].split(";") if t}
            case_type[r["id"]] = r["case_type"]
    unknown = {t for s in expected.values() for t in s} - {t.value for t in SCORED_ISSUES}
    if unknown:
        raise SystemExit(f"unknown issue labels in eval set: {unknown}")
    return rows, expected, case_type


def score(result, expected: dict[str, set[str]], case_type: dict[str, str]) -> dict:
    pred = {v.row_id: v.issue_types(scored_only=True) for v in result.verdicts}
    review = {v.row_id for v in result.verdicts if IssueType.NEEDS_REVIEW.value in v.issue_types(False)}

    per_type = {}
    for t in (t.value for t in SCORED_ISSUES):
        tp = sum(t in pred[r] and t in expected[r] for r in expected)
        fp = sum(t in pred[r] and t not in expected[r] for r in expected)
        fn = sum(t not in pred[r] and t in expected[r] for r in expected)
        if tp + fp + fn == 0:
            continue
        per_type[t] = {
            "tp": tp, "fp": fp, "fn": fn, "support": tp + fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
        }

    clean = [r for r in expected if not expected[r]]
    passed = [r for r in expected if pred[r] == expected[r]]
    by_case = defaultdict(lambda: [0, 0])
    for r in expected:
        by_case[case_type[r]][1] += 1
        by_case[case_type[r]][0] += pred[r] == expected[r]

    tp = sum(m["tp"] for m in per_type.values())
    fp = sum(m["fp"] for m in per_type.values())
    fn = sum(m["fn"] for m in per_type.values())
    return {
        "rows": len(expected),
        "row_pass_rate": len(passed) / len(expected),
        "micro_precision": tp / (tp + fp) if tp + fp else None,
        "micro_recall": tp / (tp + fn) if tp + fn else None,
        "false_positive_rate": sum(bool(pred[r]) for r in clean) / len(clean) if clean else None,
        "clean_rows": len(clean),
        "sent_to_human": len(review),
        "per_type": per_type,
        "by_case": {k: {"pass": p, "total": n} for k, (p, n) in sorted(by_case.items())},
        "review_rows": sorted(review),
        "failures": [
            {"row_id": r, "case": case_type[r], "expected": sorted(expected[r]),
             "predicted": sorted(pred[r]), "needs_review": r in review,
             "reason": next(v.reason for v in result.verdicts if v.row_id == r)}
            for r in expected if pred[r] != expected[r]
        ],
        "stats": result.stats,
    }


def fmt(x):
    return "  -  " if x is None else f"{x:5.2f}"


def print_report(name: str, s: dict) -> None:
    print(f"\n=== {name} ===")
    print(f"row pass rate     {s['row_pass_rate']:.1%}  ({round(s['row_pass_rate'] * s['rows'])}/{s['rows']})")
    print(f"micro precision   {fmt(s['micro_precision'])}")
    print(f"micro recall      {fmt(s['micro_recall'])}")
    print(f"false-pos rate    {fmt(s['false_positive_rate'])}  (clean rows with any issue raised, n={s['clean_rows']})")
    print(f"sent to human     {s['sent_to_human']}  (needs_review, not counted as issues)")
    st = s["stats"]
    if "input_tokens" in st:
        cost = (f"${st['cost_usd']:.4f}" if st.get("cost_usd") is not None
                else "n/a (subscription)" if st.get("backend") == "claude-code" else "n/a")
        print(f"tokens / cost     {st['input_tokens']:,} in, {st['output_tokens']:,} out, {cost}, {st['seconds']}s")
    print(f"\n{'issue':24}{'prec':>7}{'recall':>8}{'tp':>5}{'fp':>5}{'fn':>5}")
    for t, m in s["per_type"].items():
        print(f"{t:24}{fmt(m['precision']):>7}{fmt(m['recall']):>8}{m['tp']:>5}{m['fp']:>5}{m['fn']:>5}")
    print(f"\n{'case type':24}pass")
    for c, m in s["by_case"].items():
        print(f"{c:24}{m['pass']}/{m['total']}")
    if s["failures"]:
        print("\nfailures:")
        for f in s["failures"]:
            print(f"  {f['row_id']} [{f['case']}] expected={f['expected']} got={f['predicted']}"
                  f"{' +review' if f['needs_review'] else ''}\n      {f['reason']}")
    review_ok = [r for r in s.get("review_rows", []) if r not in {f["row_id"] for f in s["failures"]}]
    if review_ok:
        print(f"\nsent to human but otherwise correct: {', '.join(review_ok)}")


def print_repeats(runs: list[dict]) -> None:
    n = len(runs)
    print(f"\n=== agent across {n} runs ===")
    print(f"{'run':>4}{'pass':>9}{'prec':>7}{'recall':>8}{'fpr':>7}{'human':>7}")
    for i, s in enumerate(runs, 1):
        print(f"{i:>4}{s['row_pass_rate']:>9.1%}{fmt(s['micro_precision']):>7}"
              f"{fmt(s['micro_recall']):>8}{fmt(s['false_positive_rate']):>7}{s['sent_to_human']:>7}")
    rates = [s["row_pass_rate"] for s in runs]
    print(f"pass rate: mean {sum(rates) / n:.1%}, min {min(rates):.1%}, max {max(rates):.1%}")
    fails: dict[str, int] = {}
    for s in runs:
        for f in s["failures"]:
            fails[f["row_id"]] = fails.get(f["row_id"], 0) + 1
    if fails:
        print("rows that failed: " + ", ".join(f"{r} {k}/{n}" for r, k in sorted(fails.items())))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "agent", "both"], default="both")
    ap.add_argument("--eval-set", type=Path, default=ROOT / "data" / "eval_set.csv")
    ap.add_argument("--backend", default="api", choices=BACKENDS,
                    help="agent backend for --mode agent/both (claude-code = local Claude Code login)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--cache", action="store_true", help="reuse exact-key cached verdicts (off by default)")
    ap.add_argument("--out", type=Path, default=ROOT / "runs")
    ap.add_argument("--trace", action="store_true", help="stream the trace to the console")
    ap.add_argument("--repeats", type=int, default=1,
                    help="run the agent pipeline N times (LLM verdicts vary run to run)")
    args = ap.parse_args()

    rows, expected, case_type = load_eval(args.eval_set)
    out_dir = args.out / f"eval-{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    if args.mode in ("baseline", "both"):
        tr = Tracer(out_dir / "trace-baseline.jsonl", console=args.trace)
        results["baseline"] = score(run(rows, agent=None, tracer=tr), expected, case_type)
        tr.close()
        print_report("rules + reconcile (baseline)", results["baseline"])

    if args.mode in ("agent", "both"):
        if args.cache and args.repeats > 1:
            print("note: --cache makes repeats identical; drop --cache to measure variance")
        runs = []
        for i in range(1, args.repeats + 1):
            suffix = f"-{i}" if args.repeats > 1 else ""
            tr = Tracer(out_dir / f"trace-agent{suffix}.jsonl", console=args.trace)
            cache = VerdictCache(ROOT / ".leadcheck_cache") if args.cache else None
            agent = make_agent(args.backend, model=args.model, effort=args.effort, cache=cache, tracer=tr)
            try:
                runs.append(score(run(rows, agent=agent, tracer=tr), expected, case_type))
            except Exception as e:
                if is_missing_credentials(e):
                    print(NO_CREDENTIALS_HELP, file=sys.stderr)
                    return 2
                raise
            finally:
                tr.close()
            label = f"full pipeline (backend {args.backend}, {args.model}, effort {args.effort})"
            print_report(label + (f" run {i}/{args.repeats}" if args.repeats > 1 else ""), runs[-1])
        results["agent"] = runs[0]
        if args.repeats > 1:
            results["agent_runs"] = runs
            print_repeats(runs)

    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"\nWrote {out_dir}/results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
