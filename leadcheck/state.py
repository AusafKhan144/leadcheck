"""BatchState: what the pipeline knows about the whole file, shared across rows.

Per-row checks can't see a shifted join; the batch can. The agent's
find_rows_matching_slug tool reads from here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .checks import match_name_handle
from .models import Row, Verdict


@dataclass
class BatchState:
    rows: dict[str, Row] = field(default_factory=dict)        # cleaned rows, by id
    slugs: dict[str, str] = field(default_factory=dict)       # id -> LinkedIn slug (valid only)
    emails: dict[str, str] = field(default_factory=dict)      # id -> canonical email (valid only)
    seen_urls: dict[str, str] = field(default_factory=dict)   # canonical url -> first row id
    seen_emails: dict[str, str] = field(default_factory=dict)  # canonical email -> first row id
    verdicts: dict[str, Verdict] = field(default_factory=dict)

    def add(self, row: Row, slug: str | None, email: str | None) -> None:
        self.rows[row.id] = row
        if slug:
            self.slugs[row.id] = slug
        if email:
            self.emails[row.id] = email

    def rows_matching_slug(self, slug: str, min_score: float = 0.75,
                           exclude_id: str | None = None) -> list[dict]:
        """Rows in this batch whose name plausibly owns `slug`, best first."""
        hits = []
        for rid, row in self.rows.items():
            if rid == exclude_id:
                continue
            m = match_name_handle(row.full_name, slug)
            if m.score >= min_score:
                hits.append({
                    "row_id": rid,
                    "full_name": row.full_name,
                    "score": round(m.score, 3),
                    "kind": m.kind,
                    "that_rows_current_slug": self.slugs.get(rid),
                })
        return sorted(hits, key=lambda h: -h["score"])

    def fingerprint(self) -> str:
        """Stable identity of the batch contents, used in exact-key cache keys."""
        import hashlib

        h = hashlib.sha256()
        for rid in sorted(self.rows):
            r = self.rows[rid]
            h.update(f"{rid}|{r.full_name}|{self.slugs.get(rid, '')}\n".encode())
        return h.hexdigest()[:16]
