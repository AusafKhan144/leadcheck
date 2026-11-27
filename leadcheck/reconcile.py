"""Cross-row reconciliation: catch shifted joins by solving names x handles as an assignment.

The Evaboot-style bug: row A's URL belongs to row B. Looking at one row you can only
say "this doesn't match". Looking at the batch you can say "this belongs to row B, and
row A's real URL is sitting on row C" and propose the corrected mapping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

from .checks import CLEAR_MATCH, CLEAR_MISMATCH, match_name_handle


@dataclass
class Proposal:
    row_id: str
    kind: Literal["shifted_fix", "shifted_nofix", "orphan"]
    current_handle: str
    current_score: float
    source_row: str | None      # row whose handle should move here (shifted_fix)
    owner_row: str | None       # row that owns this row's current handle (shifted_*)
    proposed_score: float
    detail: str


def similarity_matrix(names: list[str], handles: list[str]) -> np.ndarray:
    return np.array([[match_name_handle(n, h).score for h in handles] for n in names])


def reconcile(names: dict[str, str], handles: dict[str, str]) -> list[Proposal]:
    """Propose fixes for rows whose handle clearly doesn't match their name.

    names:   row_id -> full name
    handles: row_id -> slug or email local part (only rows that have one)
    """
    ids = [rid for rid in handles if rid in names]
    if not ids:
        return []
    S = similarity_matrix([names[r] for r in ids], [handles[r] for r in ids])
    rows, cols = linear_sum_assignment(1.0 - S)
    assigned = dict(zip(rows, cols))

    out: list[Proposal] = []
    for i, rid in enumerate(ids):
        cur = float(S[i, i])
        if cur >= CLEAR_MISMATCH:
            continue  # not a clear mismatch: rules accept it or the agent looks at it

        # Who owns this row's current handle?
        col = S[:, i].copy()
        col[i] = -1
        owner = int(col.argmax())
        owner_ok = col[owner] >= CLEAR_MATCH

        j = int(assigned[i])
        # Only move handle j here if it's clearly this person's AND it's misplaced on row j
        # (guards against namesakes / duplicates stealing each other's URLs).
        if j != i and S[i, j] >= CLEAR_MATCH and S[j, j] < CLEAR_MATCH:
            out.append(Proposal(
                rid, "shifted_fix", handles[rid], cur, ids[j],
                ids[owner] if owner_ok else None, float(S[i, j]),
                f"'{handles[ids[j]]}' (on row {ids[j]}) matches this name"
                + (f"; current '{handles[rid]}' belongs to row {ids[owner]}" if owner_ok else ""),
            ))
        elif owner_ok:
            out.append(Proposal(
                rid, "shifted_nofix", handles[rid], cur, None, ids[owner], 0.0,
                f"current '{handles[rid]}' belongs to row {ids[owner]}; "
                "this row's own value is not in the batch",
            ))
        else:
            out.append(Proposal(
                rid, "orphan", handles[rid], cur, None, None, 0.0,
                f"'{handles[rid]}' matches no name in the batch",
            ))
    return out
