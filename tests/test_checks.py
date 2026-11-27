import pytest

from leadcheck.checks import (
    CLEAR_MATCH, CLEAR_MISMATCH, fix_name_case, handle_tokens, match_name_handle,
    parse_email, parse_linkedin,
)
from leadcheck.reconcile import reconcile


@pytest.mark.parametrize("name,slug", [
    ("Nancy Ferguson", "nancy-ferguson"),
    ("José Martínez", "jose-martinez"),
    ("Thomas Müller", "thomas-mueller"),
    ("Wei Zhang", "zhang-wei"),
    ("Ahmed Al-Sayed", "ahmed-alsayed"),
    ("Siobhán O'Connell", "siobhan-oconnell"),
    ("Ana Souza", "ana-paula-souza-3e7f10"),
    ("Nguyễn Văn An", "an-nguyen"),
])
def test_clear_matches(name, slug):
    assert match_name_handle(name, slug).score >= CLEAR_MATCH


@pytest.mark.parametrize("name,slug", [
    ("Bill Thompson", "william-thompson-82a4c1"),   # nickname
    ("Jonathan Smith", "jsmith"),                   # initials
    ("Daniel Kim", "danielle-kim"),                 # near-miss: fuzzy never clears
    ("Сергей Иванов", "sergei-ivanov"),             # transliteration variant
])
def test_ambiguous_band(name, slug):
    s = match_name_handle(name, slug).score
    assert CLEAR_MISMATCH <= s < CLEAR_MATCH


def test_clear_mismatch():
    assert match_name_handle("Nancy Ferguson", "annette-gautier").score < CLEAR_MISMATCH


def test_handle_tokens_strip_hash_and_digits():
    assert handle_tokens("john-smith-4b2a17") == ["john", "smith"]
    assert handle_tokens("klopez82") == ["klopez"]


def test_parse_linkedin():
    p = parse_linkedin("http://linkedin.com/in/Kevin-OBrien?trk=x")
    assert p.canonical == "https://www.linkedin.com/in/kevin-obrien/" and p.slug == "kevin-obrien"
    assert parse_linkedin("https://www.linkedin.com/company/acme/").error
    assert parse_linkedin("https://example.com/in/x").error


def test_parse_email():
    assert parse_email(" Kevin.OBrien@Tessellate.co ").canonical == "kevin.obrien@tessellate.co"
    bad = parse_email("daniel.weiss@@ridgeline.com")
    assert not bad.valid and bad.suggestion == "daniel.weiss@ridgeline.com"


def test_fix_name_case():
    assert fix_name_case("  KEVIN o'BRIEN ") == "Kevin O'Brien"
    assert fix_name_case("jake  morrison") == "Jake Morrison"
    assert fix_name_case("Ronald McDonald") == "Ronald McDonald"


def test_reconcile_rotation_and_orphan():
    names = {"a": "Nancy Ferguson", "b": "Annette Gautier", "c": "Marcus Oyelaran", "d": "Ryan Patel"}
    slugs = {"a": "annette-gautier", "b": "marcus-oyelaran", "c": "nancy-ferguson", "d": "olivia-brandt"}
    props = {p.row_id: p for p in reconcile(names, slugs)}
    assert props["a"].kind == "shifted_fix" and props["a"].source_row == "c"
    assert props["b"].source_row == "a" and props["c"].source_row == "b"
    assert props["d"].kind == "orphan"


def test_reconcile_off_by_one():
    names = {"x": "Oliver Grant", "y": "Nadia Haddad", "z": "Sean Murphy"}
    slugs = {"x": "nadia-haddad", "y": "sean-murphy-2c4d6e", "z": "victor-pellegrini"}
    props = {p.row_id: p for p in reconcile(names, slugs)}
    assert props["x"].kind == "shifted_nofix" and props["x"].owner_row == "y"
    assert props["y"].kind == "shifted_fix" and props["y"].source_row == "x"
    assert props["z"].kind == "shifted_fix" and props["z"].source_row == "y"


def test_reconcile_does_not_steal_from_namesake():
    # Row b is correctly matched; row a's bad slug must not grab b's URL.
    names = {"a": "John Lee", "b": "John Lee"}
    slugs = {"a": "maria-perez", "b": "john-lee"}
    props = {p.row_id: p for p in reconcile(names, slugs)}
    assert props["a"].kind == "orphan"
