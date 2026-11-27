"""CLI: python -m leadcheck run data/sample_leads.csv"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .agent import DEFAULT_MODEL, VerdictCache
from .backends import BACKENDS, make_agent
from .pipeline import run
from .report import load_rows, write_cleaned_csv, write_markdown_report
from .trace import Tracer


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="leadcheck", description="QA a lead CSV.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="check a CSV and write cleaned CSV + report + trace")
    r.add_argument("csv", type=Path)
    r.add_argument("--no-agent", action="store_true", help="rules + reconcile only (baseline)")
    r.add_argument("--backend", default="api", choices=BACKENDS,
                   help="api: Claude Messages API (needs ANTHROPIC_API_KEY). "
                        "claude-code: your local Claude Code login (local/demo use)")
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    r.add_argument("--out", type=Path, default=Path("runs"))
    r.add_argument("--no-cache", action="store_true", help="disable the exact-key verdict cache")
    r.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    run_dir = args.out / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    tracer = Tracer(run_dir / "trace.jsonl", console=not args.quiet)

    agent = None
    if not args.no_agent:
        cache = None if args.no_cache else VerdictCache(Path(".leadcheck_cache"))
        agent = make_agent(args.backend, model=args.model, effort=args.effort,
                           cache=cache, tracer=tracer)

    rows = load_rows(args.csv)
    try:
        result = run(rows, agent=agent, tracer=tracer)
    except Exception as e:  # surface auth/config problems plainly
        import anthropic

        if isinstance(e, anthropic.AuthenticationError):
            print("Anthropic API authentication failed. Set ANTHROPIC_API_KEY, use "
                  "--backend claude-code to run on your local Claude Code login, or run "
                  "with --no-agent for the rules-only baseline.", file=sys.stderr)
            return 2
        raise
    finally:
        tracer.close()

    write_cleaned_csv(result, run_dir / "cleaned.csv")
    write_markdown_report(result, run_dir / "report.md", str(args.csv))
    print(f"\nWrote {run_dir}/cleaned.csv, report.md, trace.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
