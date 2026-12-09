"""The per-question scores and their summary (docs/designdoc.md, evaluate).

question_row: one question's scores, the direct answer (greedy) against the method, each in two channels:
    text     the reply as written: the greedy reply; the method's written choice text (for a text with one option, that
             option)
    answer   the short answer: the greedy reply's answer as the judge read it (null while the judge left it unsure);
             the option the method's text names (an abstention, several options or an answer of its own score 0)
and on two scores (scoring.py: main, strict). The method's score is the mean over its orders.

summary: per group (each source; PopQA's long tail s_pop < 100 with the rewritten questions, LongTailQA's own set),
per metric, the mean of greedy, of the method, and of the method minus greedy, with a percentile bootstrap interval
that resamples blocks of questions sharing a subject or a question text (shared_core.stats.paired.bootstrap_ci)."""

from __future__ import annotations

import math

from shared_core.stats.paired import bootstrap_ci

from .method import NAMED, method_answers
from .scoring import main_correct, strict_correct

METRICS = ("main_text", "strict_text", "main_answer", "strict_answer")


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else math.nan


def question_row(q: dict, greedy_text: str, greedy_answer: str | None, greedy_resolved: bool, options: list[dict],
                 choices: list[dict]) -> dict:
    """One question's scores (module docstring). ``greedy_answer``: the judge's answer of the greedy reply (None for no
    answer); ``greedy_resolved``: False while the judge left the reply unsure (its answer-channel scores are null)."""
    golds = q["answers"]
    answers = method_answers(options, choices)
    text = [main_correct(a["written"] or "", golds) and a["how"] != "abstain" for a in answers]
    strict = [strict_correct(a["written"] or "", golds) for a in answers]
    named = [a["option"]["text"] if a["how"] in NAMED else None for a in answers]
    g_ans = greedy_answer if greedy_resolved else None
    return {
        "qid": q["qid"], "source": q["source"], "relation": q["relation"], "s_pop": q["s_pop"],
        "subject_key": q["subject_key"], "question": q["question"], "n_options": len(options),
        "method_how": [a["how"] for a in answers], "method_written": [a["written"] for a in answers],
        "greedy_text": greedy_text, "greedy_answer": greedy_answer, "greedy_resolved": greedy_resolved,
        "greedy_main_text": float(main_correct(greedy_text, golds)),
        "greedy_strict_text": float(strict_correct(greedy_text, golds)),
        "greedy_main_answer": float(main_correct(g_ans or "", golds)) if greedy_resolved else None,
        "greedy_strict_answer": float(strict_correct(g_ans or "none", golds)) if greedy_resolved else None,
        "method_main_text": _mean([float(x) for x in text]),
        "method_strict_text": _mean([float(x) for x in strict]),
        "method_main_answer": _mean([float(main_correct(n, golds)) if n else 0.0 for n in named]),
        "method_strict_answer": _mean([float(strict_correct(n, golds)) if n else 0.0 for n in named]),
    }


def blocks_of(rows: list[dict]) -> list[int]:
    """One block id per row: questions joined when they share a subject (subject_key) or a question text."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first: dict[tuple[str, str], int] = {}
    for i, r in enumerate(rows):
        for key in (("s", r["subject_key"]), ("q", r["question"])):
            j = first.setdefault(key, i)
            parent[find(i)] = find(j)
    return [find(i) for i in range(len(rows))]


GROUPS = {
    "popqa": lambda r: r["source"] == "popqa",
    "popqa-disamb": lambda r: r["source"] == "popqa-disamb",
    "entityqa": lambda r: r["source"] == "entityqa",
    "witqa": lambda r: r["source"] == "witqa",
    "popqa s_pop<100": lambda r: r["source"] == "popqa" and r["s_pop"] < 100,
}


def summary(rows: list[dict], n_boot: int, seed: int, level: float) -> list[dict]:
    """Per group and metric: n (questions with both scores), greedy, method, diff and its interval over blocks."""
    blocks = blocks_of(rows)
    out = []
    for group, keep in GROUPS.items():
        idx = [i for i, r in enumerate(rows) if keep(r)]
        for m in METRICS:
            pairs = [(rows[i][f"greedy_{m}"], rows[i][f"method_{m}"], blocks[i]) for i in idx
                     if rows[i][f"greedy_{m}"] is not None and not math.isnan(rows[i][f"method_{m}"])]
            d = [b - a for a, b, _ in pairs]
            lo, hi = bootstrap_ci(d, n_boot, seed, level, blocks=[k for _, _, k in pairs]) if pairs else (math.nan, math.nan)
            out.append({"group": group, "metric": m, "n": len(pairs), "greedy": _mean([a for a, _, _ in pairs]),
                        "method": _mean([b for _, b, _ in pairs]), "diff": _mean(d), "ci_low": lo, "ci_high": hi})
    return out
