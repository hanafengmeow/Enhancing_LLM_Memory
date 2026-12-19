"""What an adaptation of V3-A's export reports: counts of what arrived, and the list of what A's export does not hold
(a_records.py fills nothing in: each missing piece is named here and left None or NaN in the item)."""

from __future__ import annotations

from ..adapter import STATE_MAP

HASH_KEY = "a_export"           # the key of a single hash A exports without naming what it hashes
MISSING = (
    "which prompt prompt_sha256 hashes (A exports one hash; kept under the key a_export, no B prompt hash)",
    "the hash of each source file (A exports one source_sha256; kept under the key a_export)",
    "a check of the model revision (A's value is kept as exported; B has no run card to compare it with)",
    "a span token count per name (span_len): B1's span_token_count columns are NaN",
    "B votes: every B2 column and B3's six B rules are unavailable until a vote table is joined",
)
MISSING_IN_RECORDS = (
    "path and span signals (candidate records hold none): has_path and has_span are None, the 41- and 58-column "
    "sets and the top-ten membership are refused, B1's path and span columns are NaN",
    "the Greedy answer (text and finish): the caller gives it, or the item cannot be built",
)


def report(items: list[dict], split: dict | None, missing) -> dict:
    """The report of one adaptation: items, candidates by state, candidates without starts or without path signals,
    whether a split was checked, and the lines of ``missing`` that still hold for these items."""
    cands = [c for item in items for c in item["candidates"]]
    named = {"prompt_hashes": MISSING[0], "source_hashes": MISSING[1]}      # not missing once A names the entries
    missing = [m for m in missing if not any(m == line and items and all(HASH_KEY not in i[key] for i in items)
                                             for key, line in named.items())]
    spanned = [c for c in cands if c["has_span"] == 1]
    if spanned and all(c.get("span_len") is not None for c in spanned):
        missing = [m for m in missing if m != MISSING[3]]                   # the views hold the span token counts
    return {"n_items": len(items), "candidates": len(cands), "split_checked": split is not None,
            "candidates_by_state": {s: sum(1 for c in cands if c["a_state"] == s) for s in STATE_MAP.values()},
            "candidates_without_starts": sum(1 for c in cands if c["support_starts"] is None),
            "candidates_without_path_signals": sum(1 for c in cands if c["has_path"] is None),
            "missing": list(missing)}
