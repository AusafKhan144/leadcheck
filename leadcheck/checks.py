"""Deterministic checks: normalization, name-vs-handle scoring, email/URL validation.

Everything here is pure and offline. The agent only sees rows these checks can't settle.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import unquote, urlparse

from anyascii import anyascii
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

from .models import SlugMatch

# Score bands for name-vs-handle matching.
CLEAR_MATCH = 0.9      # >= : rules accept
CLEAR_MISMATCH = 0.3   # <  : rules reject (then reconcile looks for the right owner)
BASELINE_THRESHOLD = 0.6  # rules-only mode: single cut-off for the ambiguous band

FUZZY_MIN = 0.85       # Jaro-Winkler needed to count a token as a fuzzy match
PARTIAL_CAP = 0.89     # fuzzy evidence alone never reaches CLEAR_MATCH

ROLE_LOCALS = {
    "info", "sales", "contact", "hello", "admin", "support", "team", "marketing",
    "office", "hr", "jobs", "careers", "help", "enquiries", "inquiries", "noreply",
    "no-reply", "billing", "press", "partners",
}
FREE_PROVIDERS = {
    "gmail.com", "googlemail.com", "yahoo.com", "outlook.com", "hotmail.com", "live.com",
    "icloud.com", "me.com", "aol.com", "proton.me", "protonmail.com", "gmx.de", "web.de",
}

EMAIL_RE = re.compile(r"^[a-z0-9._%+'-]+@[a-z0-9-]+(\.[a-z0-9-]+)*\.[a-z]{2,}$")
_HASH_RE = re.compile(r"^(?=.*\d)[0-9a-f]{5,}$")   # LinkedIn's random suffix, e.g. 4b2a17
_GERMAN = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss",
                         "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"})


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def clean_ws(s: str | None) -> str:
    return " ".join((s or "").split())


def _ascii_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", anyascii(s).lower())


def fix_name_case(name: str) -> str:
    """Title-case names that are all-lower, all-upper, or have SHOUTED tokens.

    Leaves deliberate mixed case (McDonald, van der Berg inside a normal name) alone.
    """
    name = clean_ws(name)
    letters = [c for c in name if c.isalpha()]
    if not letters:
        return name
    all_lower = all(c.islower() for c in letters)
    all_upper = all(c.isupper() for c in letters)
    shouted = any(
        len(rest) > 2 and all(c.isupper() for c in rest)
        for tok in name.split()
        if (rest := [c for c in tok[1:] if c.isalpha()])
    )
    if all_lower or all_upper or shouted:
        return name.title()
    return name


def name_token_alts(full_name: str) -> list[set[str]]:
    """Split a name into tokens; each token is a set of ASCII spellings.

    'Müller' -> {'mueller', 'muller'}; 'Warren-Park' -> {'warrenpark', 'warren', 'park'};
    "O'Connell" -> {'oconnell'}.
    """
    out: list[set[str]] = []
    for raw in clean_ws(unicodedata.normalize("NFC", full_name)).split():
        alts = {_ascii_alnum(raw), _ascii_alnum(raw.translate(_GERMAN))}
        if "-" in raw:
            alts.update(_ascii_alnum(p) for p in raw.split("-"))
        alts.discard("")
        if alts:
            out.append(alts)
    return out


def handle_tokens(handle: str) -> list[str]:
    """Tokens of a LinkedIn slug or email local part, minus hash suffixes and digits."""
    toks = []
    for t in re.split(r"[-._+]", unquote(handle).lower()):
        t = _ascii_alnum(t)
        if not t or t.isdigit() or _HASH_RE.match(t):
            continue
        t = t.rstrip("0123456789")  # klopez82 -> klopez
        if t:
            toks.append(t)
    return toks


# ---------------------------------------------------------------------------
# Name vs handle
# ---------------------------------------------------------------------------

def _token_sim(alts: set[str], toks: list[str], joined: str) -> tuple[float, str]:
    best, how = 0.0, "missing"
    for a in alts:
        if a in toks:
            return 1.0, "exact"
        if len(a) >= 3 and a in joined and best < 0.9:
            best, how = 0.9, "substring"
        for t in toks:
            jw = JaroWinkler.similarity(a, t)
            if jw >= FUZZY_MIN and jw > best:
                best, how = jw, f"fuzzy~{t}"
            if min(len(a), len(t)) >= 3 and (a.startswith(t) or t.startswith(a)) and best < 0.75:
                best, how = 0.75, f"prefix~{t}"
            if len(t) == 1 and a[0] == t and best < 0.6:
                best, how = 0.6, f"initial~{t}"
    return best, how


def match_name_handle(full_name: str, handle: str) -> SlugMatch:
    """Score how plausibly `handle` (slug or email local part) belongs to `full_name`."""
    name = name_token_alts(full_name)
    toks = handle_tokens(handle)
    if not name or not toks:
        return SlugMatch(score=0.0, kind="none", detail="empty name or handle")
    joined = "".join(toks)
    first, last, middles = name[0], name[-1], name[1:-1]

    if len(name) == 1:
        s, how = _token_sim(first, toks, joined)
        kind = "exact" if s == 1.0 else ("partial" if s > 0 else "none")
        return SlugMatch(score=min(s, 1.0 if s == 1.0 else PARTIAL_CAP), kind=kind,
                         detail=f"single name token: {how} ({s:.2f})")

    fs, fhow = _token_sim(first, toks, joined)
    ls, lhow = _token_sim(last, toks, joined)
    detail = f"first {fhow} ({fs:.2f}), last {lhow} ({ls:.2f})"

    if fs == 1.0 and ls == 1.0:
        return SlugMatch(score=1.0, kind="exact", detail=detail)

    # Whole-name concatenation, e.g. 'marygraceokoro'
    for f in first:
        for l in last:
            if joined in (f + l, l + f):
                return SlugMatch(score=1.0, kind="exact", detail=f"concatenated name '{joined}'")

    # Initial patterns: jsmith, smithj, johns, jmsmith
    initials = set()
    for f in first:
        for l in last:
            initials |= {f[0] + l, l + f[0], f + l[0]}
            for m in middles:
                for mm in m:
                    initials.add(f[0] + mm[0] + l)
    init_score = 0.8 if joined in initials else 0.0

    if middles:
        mid = sum(_token_sim(m, toks, joined)[0] >= 0.75 for m in middles) / len(middles)
        partial = 0.5 * ls + 0.4 * fs + 0.1 * mid
    else:
        partial = 0.55 * ls + 0.45 * fs
    partial = min(partial, PARTIAL_CAP)

    if init_score >= partial and init_score > 0:
        return SlugMatch(score=init_score, kind="initials", detail=f"initials pattern '{joined}'")
    kind = "partial" if partial > 0 else "none"
    return SlugMatch(score=round(partial, 3), kind=kind, detail=detail)


# ---------------------------------------------------------------------------
# LinkedIn URLs
# ---------------------------------------------------------------------------

@dataclass
class LinkedInParse:
    canonical: str | None
    slug: str | None
    error: str | None


def parse_linkedin(url: str) -> LinkedInParse:
    raw = (url or "").strip()
    if not raw:
        return LinkedInParse(None, None, "empty")
    if not re.match(r"^https?://", raw, re.I):
        raw = "https://" + raw
    p = urlparse(raw)
    host = (p.hostname or "").lower()
    if not (host == "linkedin.com" or host.endswith(".linkedin.com")):
        return LinkedInParse(None, None, f"not a linkedin.com host ({host or 'none'})")
    m = re.match(r"^/in/([^/]+)/?$", p.path)
    if not m:
        return LinkedInParse(None, None, f"not a personal profile path ({p.path or '/'})")
    slug = unquote(m.group(1)).lower()
    return LinkedInParse(f"https://www.linkedin.com/in/{slug}/", slug, None)


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------

@dataclass
class EmailParse:
    canonical: str
    local: str
    domain: str
    valid: bool
    suggestion: str | None = None


def parse_email(email: str) -> EmailParse:
    e = (email or "").strip().lower()
    if EMAIL_RE.match(e):
        local, domain = e.split("@", 1)
        return EmailParse(e, local, domain, True)
    # Obvious repairs are suggested, never applied silently.
    sug = re.sub(r"@+", "@", e)
    if "@" in sug:
        local, domain = sug.split("@", 1)
        sug = local + "@" + domain.replace(",", ".")
    suggestion = sug if EMAIL_RE.match(sug) else None
    local, _, domain = e.partition("@")
    return EmailParse(e, local, domain, False, suggestion)


def domain_matches_company(email_domain: str, company_domain: str, company: str) -> tuple[bool, str]:
    d = email_domain.lower().strip()
    cd = company_domain.lower().strip().removeprefix("www.")
    if cd:
        if d == cd or d.endswith("." + cd):
            return True, f"{d} matches company domain {cd}"
        why = "personal mailbox" if d in FREE_PROVIDERS else "different domain"
        return False, f"{d} vs company domain {cd} ({why})"
    if d in FREE_PROVIDERS:
        return False, f"{d} is a personal mailbox"
    label = d.split(".")[0]
    score = fuzz.partial_ratio(_ascii_alnum(company), label)
    return score >= 85, f"no company domain on file; '{label}' vs '{company}' similarity {score:.0f}"


def is_role_email(local: str) -> bool:
    return local.lower() in ROLE_LOCALS
