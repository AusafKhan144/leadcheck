"""Guard against eval-set leakage: no prompt may contain both a name token and a slug
token from the same eval row (that hands the model the answer for that row)."""

import csv
import re
from pathlib import Path

import pytest
from anyascii import anyascii

from leadcheck.agent import SYSTEM_PROMPT
from leadcheck.checks import handle_tokens, parse_linkedin
from leadcheck.claude_code import CC_SYSTEM_PROMPT

EVAL = Path(__file__).resolve().parents[1] / "data" / "eval_set.csv"


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", anyascii(s).lower()) if len(w) >= 3}


def leaks(prompt: str) -> list[str]:
    pw, out = words(prompt), []
    with EVAL.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            slug = parse_linkedin(r["linkedin_url"]).slug
            if not slug:
                continue
            st = {t for t in handle_tokens(slug) if len(t) >= 3}
            hn, hs = words(r["full_name"]) & pw, st & pw
            if hn and hs:
                out.append(f"{r['id']}: name {sorted(hn)} + slug {sorted(hs)}")
    return out


@pytest.mark.parametrize("name,prompt", [("api", SYSTEM_PROMPT), ("claude-code", CC_SYSTEM_PROMPT)])
def test_prompts_do_not_contain_eval_answers(name, prompt):
    assert leaks(prompt) == [], f"{name} prompt leaks eval rows"


def test_detector_catches_a_leak():
    assert leaks("a wrong initial (jgray for Peter Gray)")
