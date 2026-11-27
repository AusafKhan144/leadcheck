# leadcheck

A QA agent for B2B lead data. It finds the bug class where a row's LinkedIn URL or email
belongs to someone else, along with the everyday defects (bad formats, role inboxes,
duplicates, wrong domains).

The core idea: **most checks don't need an LLM.** Deterministic code handles the easy
cases, a batch-level assignment catches shifted joins, the model only sees the
genuinely ambiguous rows, and anything uncertain goes to a human.

```mermaid
flowchart LR
    A[CSV] --> B[normalize]
    B --> C[deterministic checks]
    C --> D[batch reconcile<br/>names x slugs assignment]
    D -->|clear| G[verdicts]
    D -->|ambiguous only| E[Claude tool loop]
    E -->|confidence < 0.7| H[human review]
    E --> G
    H --> G
    G --> F[cleaned CSV + report.md + trace.jsonl]
```

## Quickstart

```bash
pip install -e '.[dev]'
export ANTHROPIC_API_KEY=...        # or put it in .env, never on screen
python -m leadcheck run data/sample_leads.csv
python -m leadcheck run data/sample_leads.csv --no-agent    # rules-only, no API calls
```

No API key? Run the agent step on your local Claude Code login instead:

```bash
pip install -e '.[claude-code]'     # adds claude-agent-sdk; needs Claude Code installed and logged in
python -m leadcheck run data/sample_leads.csv --backend claude-code
```

Each run writes `runs/<timestamp>/cleaned.csv`, `report.md` and `trace.jsonl`.

Flags: `--backend api|claude-code` (default `api`), `--model` (default `claude-haiku-5-5`),
`--effort low|medium|high|xhigh|max`, `--no-cache`, `--quiet`.

### Backends

| `--backend` | Runs on | How the model gets evidence |
|---|---|---|
| `api` (default) | Claude Messages API, needs `ANTHROPIC_API_KEY` | calls our four tools itself in a tool loop, then `submit_verdict` |
| `claude-code` | your local Claude Code subscription login, via `claude-agent-sdk` (falls back to `claude -p --output-format json`) | our code computes the same four tool results up front; the model gets no tools and replies with one JSON object |

`claude-code` mode runs on a local Claude Code subscription login, so there is no API key
and no per-token cost to report. It is meant for local and demo use, not for production
batches.

Both backends see the same ambiguous rows and the same record, return the same
`AgentVerdict`, and share the cache (keyed per backend), the trace and the report. The
trace records `backend` (and for `claude-code`, `transport`: `sdk` or `cli`) on every agent
event. In `claude-code` mode the model runs with built-in tools off, no MCP servers, no
user/project settings or CLAUDE.md, one turn and no saved session. Invalid JSON gets one
retry with the validation error; after that the row goes to `needs_review`. The
confidence < 0.7 gate is the same.

## How it decides

| Stage | What it does | LLM? |
|---|---|---|
| Normalize | trim/case names, lowercase emails, canonical `linkedin.com/in/<slug>/` | no |
| Checks | email format, role inboxes (`info@`), email domain vs company, URL is a profile, duplicates, name-vs-slug score | no |
| Reconcile | builds a names x slugs similarity matrix and solves it with `scipy.optimize.linear_sum_assignment`. A slug that clearly belongs to another row is a **shifted join**; if the right slug is elsewhere in the batch it proposes the fix. Same for emails. | no |
| Agent | only rows whose name/slug score is in the ambiguous band (0.3 to 0.9): nicknames, initials, transliteration, compound surnames, near-miss names | yes |
| Gate | agent confidence < 0.7, refusals and errors become `needs_review` | no |

Name-vs-slug scoring is exact-token first (after transliteration: `Müller` -> `mueller`/`muller`,
`Сергей` -> `sergey`, hash suffixes like `-4b2a17` dropped). Fuzzy similarity alone is capped
below the "clear" line on purpose: `Daniel` vs `danielle` looks 95% similar and is a different
person, so it goes to the agent.

### The agent

- Claude via the Messages API, default `claude-haiku-5-5` at effort `low`. The model is a flag.
- Tools: `name_slug_similarity`, `nickname_variants`, `find_rows_matching_slug` (reads
  batch state, which is the cross-row part), `email_domain_matches_company`.
- Output: a `submit_verdict` tool with a strict schema, validated by a Pydantic model
  (`AgentVerdict`). Invalid verdicts go back to the model as tool errors.
- Not forced `tool_choice`: Opus 5.5 / Sonnet 5.5 reject it, and the model is configurable.
  It uses `auto` plus strict schemas plus one nudge if the model answers in prose.
- **Exact-key verdict cache only.** A semantic cache would hand one person's verdict to a
  near-identical row that is a different person, which is the exact bug this tool catches.
- **Honest limit:** it never fetches LinkedIn. It checks whether data is *plausible*, not
  whether it is *true*.

## Evals

`data/eval_set.csv` has 43 labelled rows, separate from the demo file, weighted toward hard
cases (nicknames, initials, hash suffixes, shifted joins, foreign names, look-alike names).

```bash
python evals/run_eval.py --mode baseline   # no API calls
python evals/run_eval.py --mode agent
python evals/run_eval.py --mode both
python evals/run_eval.py --mode both --backend claude-code   # on your Claude Code login
python evals/run_eval.py --mode agent --backend claude-code --repeats 3   # variance
```

It reports per-issue precision/recall, false-positive rate on clean rows, row-level pass
rate, rows sent to a human, tokens and cost. `needs_review` is not counted as a defect
claim; it is reported as human-review load.

Measured results (one run each; agent = `--backend claude-code`, `claude-haiku-5-5`,
effort low, prompt v1):

| | rules + reconcile | full pipeline |
|---|---|---|
| Row pass rate | 81.4% (35/43) | 97.7% (42/43) |
| Micro precision / recall | 0.77 / 0.91 | 0.96 / 1.00 |
| False-positive rate (clean rows) | 0.27 (6/22) | 0.05 (1/22) |
| Sent to a human | 0 | 2 |
| Rows the model saw / time | 0 / <1s | ambiguous band only / 48s, 31K in + 2.1K out tokens |

All 8 baseline failures are in the ambiguous band: 6 false alarms on nicknames / compound
surnames, 2 misses on look-alike names (Michael vs Michelle, Daniel vs Danielle). The agent
fixed 7 of them.

The one it got wrong (e08, Peggy Walsh / `margaret-walsh`) is the honest problem: the
model's own reason said "Peggy is a common short form of Margaret, so the slug could belong
to this person", yet it returned `slug_mismatch` with low confidence. The nickname tool had
even returned `margaret`. Cause: the verdict rules offered no way to say "unsure", so a
hedge came out as a defect claim. Prompt v2 adds an explicit unsure verdict (`flagged`
with no issues → human review). Re-measure with `--repeats 3`; one row out of 43 is within
run-to-run noise, so a single green run proves nothing.

Caveat: the eval set and the rules were written by the same person, so the 100% scores on
the purely deterministic categories (formats, role emails, domains) show the rules do what
they say, not that they generalise. The ambiguous band is the part worth measuring.

## Layout

```
leadcheck/
  cli.py        python -m leadcheck run <csv>
  pipeline.py   orchestrates the stages
  models.py     Row, Issue, Verdict, AgentVerdict (pydantic)
  checks.py     normalization, name-vs-handle scoring, email/URL checks
  reconcile.py  cross-row assignment (shifted joins)
  agent.py      backend base + api backend (Claude tool loop), exact-key cache
  claude_code.py  claude-code backend (claude-agent-sdk, `claude -p` fallback)
  backends.py   --backend factory
  state.py      BatchState
  nicknames.py  English nickname table
  trace.py      JSONL trace + console output
  report.py     cleaned CSV + markdown report
data/sample_leads.csv   20-row demo file
data/eval_set.csv       43 labelled rows
evals/run_eval.py
tests/
```

## Status

- [x] Deterministic checks, reconcile, agent loop, report, CLI, tests (43 passing; both backends tested with mocked SDK / client / subprocess)
- [x] `claude-code` backend (local Claude Code login)
- [x] Baseline eval
- [ ] Agent eval run (either backend)
- [ ] Langfuse tracing (time-boxed, optional; JSONL trace is the primary)
