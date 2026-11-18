"""The study's inputs, built once on the CPU (scripts/routes/build_inputs.py), and the view the method arms get.

Cohort: the known pairs of a pairs file that BiPO scored, in a cold citation bin. Per paper the row holds what a method
may see (the open question, the greedy answer, the paper's first stored samples exactly as generated: text, finish
reason, token count) and, apart, what only the diagnostic and the read may see: ``gold`` (the true authors) and
``evaluation`` (the paper's 100 stored samples, for historical novelty, and the model's own top lists by total
probability, the diagnostic's alternatives). ``method_view`` drops both (version 2 of the input, 2026-11-17: version 1
took the first samples from gen-select's grouped lists, whose shown text can come from a later sample; Codex's review).
"""

from __future__ import annotations

import ast

EVAL_KEYS = ("gold", "evaluation")       # everything a method arm must never read


def authors_of(pair: dict) -> list[str]:
    """The true author list of a pairs-file row (stored as a list or as its Python text)."""
    a = pair["authors"]
    return list(a) if isinstance(a, list) else list(ast.literal_eval(a))


def stored_samples(rows: list[dict], n: int | None = None) -> list[dict]:
    """A paper's stored samples in sample order (all, or the first ``n``), as generated: index, text, finish reason,
    token count. Refuses a paper whose samples are not 0 .. k-1 without gaps."""
    rows = sorted(rows, key=lambda r: r["sample_index"])
    if [r["sample_index"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"{rows[0]['paper_id'] if rows else '?'}: sample indices are not 0 .. k-1")
    if n is not None and n > len(rows):
        raise ValueError(f"{rows[0]['paper_id']}: {n} samples asked, {len(rows)} stored")
    return [{"sample_index": r["sample_index"], "text": r["text"], "finish_reason": r["finish_reason"],
             "n_tokens": r["n_tokens"]} for r in rows[:n]]


def top_lists(group: dict, n: int, skip_texts: set[str]) -> list[str]:
    """The shown texts of the paper's ``n`` distinct lists ranked first by total probability, leaving out texts in
    ``skip_texts``. Chosen without the true authors."""
    lists = {l["list_id"]: l for l in group["lists"]}
    out = []
    for i in group["ranks"]["total_probability"]:
        t = lists[i]["shown_text"]
        if t.strip() and t not in skip_texts and t not in out:
            out.append(t)
        if len(out) == n:
            break
    return out


def build_row(pair: dict, group: dict, samples: list[dict], n_ordinary: int, n_alternatives: int) -> dict:
    """One cohort paper: the method's view, and apart its gold and evaluation parts."""
    every = stored_samples(samples)
    return {"paper_id": pair["paper_id"], "title": pair["title"], "year": pair["year"], "field": pair["field"],
            "citation_bin": pair["citation_bin"], "block_id": pair["block_id"], "question": pair["x_text"],
            "greedy_text": pair["y_minus"], "greedy_finish": pair["finish_reason"],
            "ordinary_samples": every[:n_ordinary],
            "gold": {"authors": authors_of(pair)},
            "evaluation": {"history_samples": [{"text": s["text"], "finish_reason": s["finish_reason"]} for s in every],
                           "own_top_lists": top_lists(group, n_alternatives, {pair["y_minus"]})}}


def method_view(paper: dict) -> dict:
    """The paper without its gold and evaluation parts: the only form a method arm is given."""
    return {k: v for k, v in paper.items() if k not in EVAL_KEYS}
