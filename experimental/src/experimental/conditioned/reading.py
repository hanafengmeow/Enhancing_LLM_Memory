"""The identity read of two settings on the same papers (evaluator side): which true authors setting a names that
setting b did not (recovered), and which b named that a no longer does (lost). Counted per true author, not per
paper, so a paper that keeps its first author and adds three later ones counts three recovered identities, where the
rescue count (M 0 -> > 0) counts nothing."""

from __future__ import annotations


def identity_changes(table: dict, pids: list, a: str, b: str) -> tuple[dict, list[dict]]:
    """table[pid][setting]["true"] is the set of true authors that setting's answer names, each a sortable value: the
    read script gives (true author, copy) pairs, so a true author written twice in the true list counts once per copy.
    Returns the totals and one row per recovered or lost author, its ``author`` that value as given."""
    rows = []
    for pid in pids:
        ta, tb = table[pid][a]["true"], table[pid][b]["true"]
        rows += [{"paper_id": pid, "author": t, "change": "recovered"} for t in sorted(ta - tb)]
        rows += [{"paper_id": pid, "author": t, "change": "lost"} for t in sorted(tb - ta)]
    totals = {"recovered_ids": sum(r["change"] == "recovered" for r in rows),
              "lost_ids": sum(r["change"] == "lost" for r in rows),
              "papers_recovering": len({r["paper_id"] for r in rows if r["change"] == "recovered"}),
              "papers_losing": len({r["paper_id"] for r in rows if r["change"] == "lost"})}
    return totals, rows
