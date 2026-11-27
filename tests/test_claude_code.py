"""claude-code backend tests. The SDK's query() and the `claude -p` subprocess are both
mocked, the way the api tests mock the Messages client. No Claude Code is invoked."""

import json
import subprocess

import pytest

sdk = pytest.importorskip("claude_agent_sdk")
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock  # noqa: E402

from leadcheck.agent import LeadAgent, VerdictCache  # noqa: E402
from leadcheck.claude_code import CC_SYSTEM_PROMPT, ClaudeCodeAgent, parse_verdict  # noqa: E402
from leadcheck.models import Row  # noqa: E402
from leadcheck.pipeline import run  # noqa: E402
from leadcheck.report import write_cleaned_csv, write_markdown_report  # noqa: E402
from leadcheck.trace import Tracer  # noqa: E402

ROWS = [Row(id="r1", full_name="Bill Thompson", company="Corvid", company_domain="corvid.com",
            email="bill.thompson@corvid.com",
            linkedin_url="https://www.linkedin.com/in/william-thompson-82a4c1/")]


def vjson(status="ok", issues=(), conf=0.9, url="", reason="Bill is short for William"):
    return json.dumps({"status": status, "issues": list(issues), "confidence": conf,
                       "proposed_linkedin_url": url, "reason": reason})


class FakeSDK:
    """Stands in for claude_agent_sdk.query: yields real SDK message objects."""

    def __init__(self, replies, error=None):
        self.replies = list(replies)
        self.error = error
        self.calls = []

    def __call__(self, *, prompt, options):
        self.calls.append({"prompt": prompt, "options": options})
        error, replies = self.error, self.replies

        async def gen():
            if error:
                raise error
            text = replies.pop(0)
            yield AssistantMessage(content=[TextBlock(text=text)], model="claude-haiku-5-5")
            yield ResultMessage(subtype="success", duration_ms=5, duration_api_ms=4,
                                is_error=False, num_turns=1, session_id="s1", result=text,
                                usage={"input_tokens": 700, "output_tokens": 40})
        return gen()


class FakeCLI:
    """Stands in for subprocess.run of `claude -p --output-format json`."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, cmd, stdin, timeout):
        self.calls.append({"cmd": cmd, "stdin": stdin})
        r = self.replies.pop(0)
        if isinstance(r, dict):  # raw result object
            return subprocess.CompletedProcess(cmd, 1 if r.get("is_error") else 0, json.dumps(r), "")
        out = {"type": "result", "subtype": "success", "is_error": False, "result": r,
               "usage": {"input_tokens": 650, "output_tokens": 30}}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_sdk_happy_path_records_backend(tmp_path):
    fake = FakeSDK([vjson()])
    tr = Tracer(tmp_path / "trace.jsonl", console=False)
    res = run(ROWS, agent=ClaudeCodeAgent(sdk_query=fake, tracer=tr), tracer=tr)
    tr.close()
    v = res.verdicts[0]
    assert v.status == "ok" and v.decided_by == "agent" and v.backend == "claude-code"
    assert res.stats["backend"] == "claude-code" and res.stats["transport_counts"] == {"sdk": 1, "cli": 0}
    assert res.stats["cost_usd"] is None and res.stats["input_tokens"] == 700

    ev = events(tmp_path / "trace.jsonl")
    verdict_ev = next(e for e in ev if e["step"] == "agent_verdict")
    assert verdict_ev["backend"] == "claude-code" and verdict_ev["transport"] == "sdk"
    tools = [e for e in ev if e["step"] == "tool_call"]
    assert {e["tool"] for e in tools} == {"name_slug_similarity", "nickname_variants",
                                         "find_rows_matching_slug", "email_domain_matches_company"}
    assert all(e["precomputed"] and e["backend"] == "claude-code" for e in tools)
    assert next(e for e in ev if e["step"] == "run_start")["backend"] == "claude-code"


def test_model_is_isolated_and_gets_tool_results():
    fake = FakeSDK([vjson()])
    run(ROWS, agent=ClaudeCodeAgent(sdk_query=fake))
    opts, prompt = fake.calls[0]["options"], fake.calls[0]["prompt"]
    assert opts.tools == [] and opts.setting_sources == [] and opts.strict_mcp_config is True
    assert opts.mcp_servers == {} and opts.max_turns == 1
    assert opts.system_prompt == CC_SYSTEM_PROMPT
    assert opts.model == "claude-haiku-5-5" and opts.effort == "low"
    assert "no-session-persistence" in opts.extra_args
    for name in ("name_slug_similarity", "nickname_variants", "find_rows_matching_slug",
                 "email_domain_matches_company", "william-thompson-82a4c1"):
        assert name in prompt
    assert '"william"' in prompt  # nickname_variants result for Bill was computed and included


def test_code_fenced_json_is_accepted():
    fake = FakeSDK(["```json\n" + vjson() + "\n```"])
    assert run(ROWS, agent=ClaudeCodeAgent(sdk_query=fake)).verdicts[0].status == "ok"


def test_invalid_output_retries_once_with_error():
    fake = FakeSDK(["I think it's fine.", vjson(conf=0.85)])
    v = run(ROWS, agent=ClaudeCodeAgent(sdk_query=fake)).verdicts[0]
    assert v.status == "ok" and len(fake.calls) == 2
    assert "rejected" in fake.calls[1]["prompt"] and "JSON object" in fake.calls[1]["prompt"]


def test_schema_violation_retries_then_needs_review():
    fake = FakeSDK([vjson(conf=1.7), vjson(status="maybe")])
    v = run(ROWS, agent=ClaudeCodeAgent(sdk_query=fake)).verdicts[0]
    assert len(fake.calls) == 2
    assert v.status == "flagged" and v.issue_types(False) == {"needs_review"}
    assert "invalid output after retry" in v.reason


def test_low_confidence_gate_unchanged():
    fake = FakeSDK([vjson(conf=0.5)])
    v = run(ROWS, agent=ClaudeCodeAgent(sdk_query=fake)).verdicts[0]
    assert v.status == "flagged" and "needs_review" in v.issue_types(False)
    assert v.issue_types(True) == set()


def test_mismatch_verdict():
    fake = FakeSDK([vjson("flagged", ["slug_mismatch"], 0.9, reason="different person")])
    v = run(ROWS, agent=ClaudeCodeAgent(sdk_query=fake)).verdicts[0]
    assert v.issue_types() == {"slug_mismatch"}


def test_sdk_error_falls_back_to_cli(tmp_path):
    fake = FakeSDK([], error=RuntimeError("CLI connection lost"))
    cli = FakeCLI([vjson()])
    tr = Tracer(tmp_path / "trace.jsonl", console=False)
    res = run(ROWS, agent=ClaudeCodeAgent(sdk_query=fake, cli_runner=cli, tracer=tr), tracer=tr)
    tr.close()
    assert res.verdicts[0].status == "ok" and res.stats["transport_counts"] == {"sdk": 0, "cli": 1}
    cmd = cli.calls[0]["cmd"]
    assert cmd[1:4] == ["-p", "--output-format", "json"]
    i = cmd.index("--tools")
    assert cmd[i + 1] == "" and "--strict-mcp-config" in cmd and "--no-session-persistence" in cmd
    assert cmd[cmd.index("--setting-sources") + 1] == "" and cmd[cmd.index("--max-turns") + 1] == "1"
    assert cmd[cmd.index("--model") + 1] == "claude-haiku-5-5"
    assert "nickname_variants" in cli.calls[0]["stdin"]  # prompt goes over stdin, not argv
    ev = events(tmp_path / "trace.jsonl")
    assert any(e["step"] == "agent_fallback" for e in ev)
    assert next(e for e in ev if e["step"] == "agent_verdict")["transport"] == "cli"


def test_sdk_missing_uses_cli_with_same_retry():
    cli = FakeCLI(["not json", vjson()])
    agent = ClaudeCodeAgent(use_sdk=False, cli_runner=cli)
    v = run(ROWS, agent=agent).verdicts[0]
    assert v.status == "ok" and len(cli.calls) == 2 and "rejected" in cli.calls[1]["stdin"]


def test_cli_error_goes_to_needs_review():
    cli = FakeCLI([{"type": "result", "subtype": "error_during_execution", "is_error": True,
                    "result": "Not logged in"}])
    v = run(ROWS, agent=ClaudeCodeAgent(use_sdk=False, cli_runner=cli)).verdicts[0]
    assert v.issue_types(False) == {"needs_review"} and "Not logged in" in v.reason


def test_cli_missing_goes_to_needs_review():
    def boom(cmd, stdin, timeout):
        raise FileNotFoundError("claude")
    v = run(ROWS, agent=ClaudeCodeAgent(use_sdk=False, cli_runner=boom)).verdicts[0]
    assert v.issue_types(False) == {"needs_review"} and "not found" in v.reason


def test_cache_works_and_is_per_backend(tmp_path):
    cache = VerdictCache(tmp_path)
    run(ROWS, agent=ClaudeCodeAgent(sdk_query=FakeSDK([vjson()]), cache=cache))
    again = FakeSDK([])
    assert run(ROWS, agent=ClaudeCodeAgent(sdk_query=again, cache=cache)).verdicts[0].status == "ok"
    assert again.calls == []

    class NoCalls:
        messages = None
    api = LeadAgent(client=NoCalls(), cache=cache)
    with pytest.raises(AttributeError):  # api backend must not reuse claude-code's verdict
        run(ROWS, agent=api)


def test_clear_rows_never_reach_backend():
    rows = [Row(id="r2", full_name="Nancy Ferguson", email="nancy.ferguson@x.io",
                company_domain="x.io", linkedin_url="https://www.linkedin.com/in/nancy-ferguson/")]
    fake = FakeSDK([])
    assert run(rows, agent=ClaudeCodeAgent(sdk_query=fake)).verdicts[0].status == "ok"
    assert fake.calls == []


def test_report_and_csv(tmp_path):
    res = run(ROWS, agent=ClaudeCodeAgent(sdk_query=FakeSDK([vjson()])))
    write_cleaned_csv(res, tmp_path / "cleaned.csv")
    write_markdown_report(res, tmp_path / "report.md", "x.csv")
    md = (tmp_path / "report.md").read_text()
    assert "backend `claude-code`" in md and "subscription" in md and "1 via claude-agent-sdk" in md
    assert "qa_status" in (tmp_path / "cleaned.csv").read_text()


def test_parse_verdict_errors():
    assert parse_verdict("")[1]
    assert parse_verdict("[1, 2]")[1]
    assert parse_verdict('prefix {"status": "ok"} suffix')[1].startswith("schema validation failed")


def test_unsure_verdict_goes_to_human_without_a_defect_claim():
    fake = FakeSDK([vjson("flagged", [], 0.6, reason="Peggy may be Margaret; unsure")])
    v = run(ROWS, agent=ClaudeCodeAgent(sdk_query=fake)).verdicts[0]
    assert v.issue_types(scored_only=False) == {"needs_review"} and v.issue_types() == set()
