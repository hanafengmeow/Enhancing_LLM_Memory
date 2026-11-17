"""The study's inputs, built once on the CPU (scripts/routes/build_inputs.py), and the gold-free view the method arms
get.

Cohort: the pairs of a pairs file (BiPO's known tune pairs, rewritten) whose citation bin is cold. Per paper the row
holds what the method may see (the open question, the greedy answer, the first ordinary samples, the model's own top
lists) and, kept apart under ``gold``, what only the diagnostic and the read may see (the true authors).
"""

from __future__ import annotations

import ast

GOLD_KEYS = ("gold",)                    # everything a method arm must never read


def authors_of(pair: dict) -> list[str]:
    """The true author list of a pairs-file row (stored as a list or as its Python text)."""
    a = pair["authors"]
    return list(a) if isinstance(a, list) else list(ast.literal_eval(a))


def sample_texts(group: dict, n: int) -> list[str]:
    """The texts of the paper's first ``n`` sampled answers, by sample index, as gen-select grouped them (a list's
    shown text stands for every answer that wrote that list; an answer that named nobody is "")."""
    by_sample = {}
    for l in group["lists"]:
        for s in l["samples"]:
            by_sample[int(s)] = l["shown_text"]
    k = int(group["k"])
    if n > k:
        raise ValueError(f"{group['paper_id']}: {n} samples asked, {k} grouped")
    return [by_sample.get(i, "") for i in range(n)]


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


def people_spellings(group: dict) -> list[str]:
    """Every spelling of every person named in the paper's grouped samples (the historical pool of the read)."""
    return sorted({s for p in group["people"] for s in p["spellings"]})


def build_row(pair: dict, group: dict, n_ordinary: int, n_alternatives: int) -> dict:
    """One cohort paper: the method's view, and the true authors under ``gold``."""
    return {"paper_id": pair["paper_id"], "title": pair["title"], "year": pair["year"], "field": pair["field"],
            "citation_bin": pair["citation_bin"], "block_id": pair["block_id"], "question": pair["x_text"],
            "greedy_text": pair["y_minus"], "greedy_finish": pair["finish_reason"],
            "ordinary_texts": sample_texts(group, n_ordinary),
            "own_top_lists": top_lists(group, n_alternatives, {pair["y_minus"]}),
            "history_spellings": people_spellings(group),
            "gold": {"authors": authors_of(pair)}}


def method_view(paper: dict) -> dict:
    """The paper without its gold part: the only form a method arm is given."""
    return {k: v for k, v in paper.items() if k not in GOLD_KEYS}
