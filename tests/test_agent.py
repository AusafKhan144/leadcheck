"""Agent loop tests with a scripted fake client (no API calls)."""

from types import SimpleNamespace as NS

from leadcheck.agent import LeadAgent, VerdictCache
from leadcheck.models import Row
from leadcheck.pipeline import run


def tool_use(name, inp, i=[0]):
    i[0] += 1
    return NS(type="tool_use", id=f"tu_{i[0]}", name=name, input=inp)


def resp(*blocks, stop="tool_use"):
    return NS(stop_reason=stop, content=list(blocks), usage=NS(input_tokens=100, output_tokens=20))


def verdict(status="ok", issues=(), conf=0.9, url="", reason="r"):
    return tool_use("submit_verdict", {"status": status, "issues": list(issues), "confidence": conf,
                                       "proposed_linkedin_url": url, "reason": reason})


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append({**kw, "messages": list(kw["messages"])})  # snapshot; loop mutates it
        return self.script.pop(0)


ROWS = [Row(id="r1", full_name="Bill Thompson", company="Corvid", company_domain="corvid.com",
            email="bill.thompson@corvid.com",
            linkedin_url="https://www.linkedin.com/in/william-thompson-82a4c1/")]


def test_tool_then_verdict():
    client = FakeClient([
        resp(tool_use("nickname_variants", {"first_name": "Bill"})),
        resp(verdict(reason="Bill is short for William")),
    ])
    res = run(ROWS, agent=LeadAgent(client=client))
    v = res.verdicts[0]
    assert v.status == "ok" and v.decided_by == "agent" and v.backend == "api"
    # tool result fed back to the model on turn 2
    last = client.calls[1]["messages"][-1]["content"][0]
    assert last["type"] == "tool_result" and "william" in last["content"]
    assert client.calls[0]["tool_choice"] == {"type": "auto"}


def test_nudge_when_model_answers_in_prose():
    client = FakeClient([
        resp(NS(type="text", text="Looks fine."), stop="end_turn"),
        resp(verdict()),
    ])
    assert run(ROWS, agent=LeadAgent(client=client)).verdicts[0].status == "ok"
    assert len(client.calls) == 2


def test_invalid_verdict_is_returned_as_tool_error():
    client = FakeClient([resp(verdict(conf=1.7)), resp(verdict(conf=0.8))])
    res = run(ROWS, agent=LeadAgent(client=client))
    err = client.calls[1]["messages"][-1]["content"][0]
    assert err.get("is_error") is True
    assert res.verdicts[0].status == "ok"


def test_low_confidence_goes_to_human():
    client = FakeClient([resp(verdict(conf=0.5))])
    v = run(ROWS, agent=LeadAgent(client=client)).verdicts[0]
    assert v.status == "flagged" and "needs_review" in v.issue_types(scored_only=False)
    assert v.issue_types(scored_only=True) == set()


def test_refusal_goes_to_human():
    client = FakeClient([resp(stop="refusal")])
    v = run(ROWS, agent=LeadAgent(client=client)).verdicts[0]
    assert "needs_review" in v.issue_types(scored_only=False)


def test_mismatch_verdict():
    client = FakeClient([resp(verdict("flagged", ["slug_mismatch"], 0.85))])
    v = run(ROWS, agent=LeadAgent(client=client)).verdicts[0]
    assert v.issue_types() == {"slug_mismatch"} and v.status == "flagged"


def test_exact_key_cache(tmp_path):
    cache = VerdictCache(tmp_path)
    c1 = FakeClient([resp(verdict())])
    run(ROWS, agent=LeadAgent(client=c1, cache=cache))
    c2 = FakeClient([])
    v = run(ROWS, agent=LeadAgent(client=c2, cache=cache)).verdicts[0]
    assert v.status == "ok" and c2.calls == []
    # A different row (different name) must not hit the cache.
    other = [ROWS[0].model_copy(update={"full_name": "Will Thompson"})]
    c3 = FakeClient([resp(verdict())])
    run(other, agent=LeadAgent(client=c3, cache=cache))
    assert len(c3.calls) == 1


def test_clear_rows_never_reach_agent():
    rows = [Row(id="r2", full_name="Nancy Ferguson", email="nancy.ferguson@x.io",
                company_domain="x.io", linkedin_url="https://www.linkedin.com/in/nancy-ferguson/")]
    client = FakeClient([])
    assert run(rows, agent=LeadAgent(client=client)).verdicts[0].status == "ok"
    assert client.calls == []


def test_unsure_verdict_goes_to_human_without_a_defect_claim():
    client = FakeClient([resp(verdict("flagged", [], 0.6, reason="Peggy may be Margaret; unsure"))])
    v = run(ROWS, agent=LeadAgent(client=client)).verdicts[0]
    assert v.status == "flagged"
    assert v.issue_types(scored_only=False) == {"needs_review"}
    assert v.issue_types(scored_only=True) == set()


def test_prompts_offer_an_unsure_verdict():
    from leadcheck.agent import SYSTEM_PROMPT
    from leadcheck.claude_code import CC_SYSTEM_PROMPT
    for p in (SYSTEM_PROMPT, CC_SYSTEM_PROMPT):
        assert 'status "flagged" with issues []: you are unsure' in p


def test_cli_without_credentials_prints_help_not_traceback(tmp_path, monkeypatch, capsys):
    from leadcheck.cli import main
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))                     # no saved `ant` profile
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")  # nothing leaves the machine
    code = main(["run", "data/sample_leads.csv", "--quiet", "--no-cache", "--out", str(tmp_path)])
    assert code == 2
    assert "--backend claude-code" in capsys.readouterr().err
