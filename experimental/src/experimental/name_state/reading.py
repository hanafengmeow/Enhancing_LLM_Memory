"""The read of a name_state run: one row per stored name with what it is (labels.py), the simple scores that need no
hidden state, and the probe's out-of-fold score at every stored layer; then the AUC of every score in every group of
names. No threshold, nothing called a pass: an exploratory read (research.md).

Scores (higher = more like a true author): ``probe_L<l>`` (probe.py, on the state at the name's last token, block l);
``minus_position`` (earlier in the list); ``mean_logp`` (the mean log probability of the name's own tokens in the
answer); ``sample_count`` (how many of the paper's 100 sampled answers write this spelling).
Groups of names: citation band (all, <=32, 33-256, >=257 citations) x paper group x which answers (all; greedy and top
only, chosen without the true authors) x which made-up names (all; `elsewhere`: also a true author of another build or
tune paper by surname + initial; the rest).
"""

from __future__ import annotations

import numpy as np

from .labels import MADE_UP, TRUE, author_index, label_answer
from .probe import auc, bootstrap_auc

LOW = ("0-2", "3-4", "5-8", "9-16", "17-32")
MID = ("33-64", "65-128", "129-256")
BANDS = ("all", "<=32", "33-256", ">=257")
SIMPLE = ("minus_position", "mean_logp", "sample_count")


def band_of(citation_bin: str) -> str:
    return "<=32" if citation_bin in LOW else "33-256" if citation_bin in MID else ">=257"


def name_table(rows: list[dict], answers: dict[str, dict], papers: dict[str, dict]) -> list[dict]:
    """One row per stored segment (run.py's rows, the input answers by answer_id, the papers by id)."""
    index, out = author_index(papers), []
    for r in rows:
        a, p = answers[r["answer_id"]], papers[r["paper_id"]]
        labels = label_answer(p, a["text"], a["finish_reason"], [s["text"] for s in r["segments"]], index)
        counts = {" ".join(k.casefold().split()): v for k, v in a["spelling_counts"].items()}
        for s, lab in zip(r["segments"], labels):
            logps = r["token_logps"][s["token_first"]:s["token_last"] + 1]
            out.append({"state_row": s["state_row"], "answer_id": r["answer_id"], "paper_id": r["paper_id"], "segment": s["segment"],
                        "name": s["text"], **lab, "source": a["source"], "list_rank": a["rank"], "list_n_answers": a["n_answers"],
                        "citation_bin": p["citation_bin"], "band": band_of(p["citation_bin"]), "group": p["group"], "part": p["part"],
                        "block_id": p["block_id"], "minus_position": -(s["segment"] + 1), "mean_logp": float(np.mean(logps)),
                        "sample_count": counts.get(" ".join(s["text"].casefold().split()), 0)})
    return out


def usable(table: list[dict]) -> list[dict]:
    return [t for t in table if t["kind"] in (TRUE, MADE_UP)]


def cells(names: list[dict]):
    """``(band, group, answers, negatives, boolean mask over names)`` of every group of names (module docstring)."""
    band = np.array([n["band"] for n in names])
    group = np.array([n["group"] for n in names])
    natural = np.array([n["source"] != "true_name" for n in names])
    true = np.array([n["kind"] == TRUE for n in names])
    elsewhere = np.array([bool(n["elsewhere"]) for n in names])
    for b in BANDS:
        for g in ("all", *sorted(set(group))):
            for src in ("all", "greedy+top"):
                for neg in ("all", "elsewhere", "not_elsewhere"):
                    m = (band == b if b != "all" else True) & (group == g if g != "all" else True)
                    m = m & (natural if src == "greedy+top" else True)
                    m = m & (true | (elsewhere if neg == "elsewhere" else ~elsewhere if neg == "not_elsewhere" else True))
                    yield b, g, src, neg, np.asarray(m, dtype=bool) & np.ones(len(names), dtype=bool)


def within_paper_auc(scores: np.ndarray, y: np.ndarray, paper: np.ndarray) -> tuple[float, int]:
    """The mean over papers that have both kinds of the paper's own AUC, and how many such papers."""
    values = []
    order = np.argsort(paper, kind="stable")
    bounds = np.flatnonzero(np.r_[True, paper[order][1:] != paper[order][:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        v = auc(scores[idx], y[idx])
        if not np.isnan(v):
            values.append(v)
    return (float(np.mean(values)), len(values)) if values else (float("nan"), 0)


def auc_table(names: list[dict], scores: dict[str, np.ndarray], n_boot: int, seed: int, interval_for=()) -> list[dict]:
    """One row per group of names and score: the counts, the pooled AUC, the within-paper AUC, and for the scores named
    in ``interval_for`` a bootstrap interval of the pooled AUC over papers (paper groups all and known only)."""
    y = np.array([n["kind"] == TRUE for n in names])
    paper = np.array([n["paper_id"] for n in names])
    out = []
    for b, g, src, neg, m in cells(names):
        n_true, n_false = int((y & m).sum()), int((~y & m).sum())
        for name, s in scores.items():
            row = {"band": b, "group": g, "answers": src, "made_up": neg, "score": name, "n_true": n_true, "n_made_up": n_false,
                   "auc": auc(s[m], y[m]), "auc_low": None, "auc_high": None}
            row["auc_within_paper"], row["papers_with_both"] = within_paper_auc(s[m], y[m], paper[m])
            if name in interval_for and g in ("all", "known") and n_true and n_false:
                row["auc_low"], row["auc_high"] = bootstrap_auc(s[m], y[m], paper[m], n_boot, seed)
            out.append(row)
    return out
