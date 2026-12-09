"""The per-question scores and their summary (docs/designdoc.md, evaluate).

question_row: one question's scores, the direct answer (greedy) against the method, each in two channels:
    text     the reply as written: the greedy reply; the method's written choice text (for a text with one option, that
             option)
    answer   the short answer: the greedy reply's answer as the judge read it (null while the judge left it unsure);
             the option the method's text names (an abstention, several options or an answer of its own score 0)
and on two scores (scoring.py: main, strict), each side by the same rule: a refusal or the method's "none" is scored as
written on main (Mallen's substring rule, as the prior work did; it rarely matches by chance) and is wrong on strict.
The method's score is the mean over its orders. Beside the method, the order-free selectors (selector.py: the option
whose candidates hold the best forward score, whole or per token; fwd_sum_*, fwd_mean_*) in the answer channel.

summary: per group (each source; PopQA's 1,399 originals with s_pop < 100; LongTailQA's own set: the 939 of them it did
not rewrite plus its 460 rewritten questions, so the numbers compare with that paper),
per side (the method, fwd_sum, fwd_mean) and metric, the mean of greedy, of the side, and of the side minus greedy, with a percentile bootstrap interval
that resamples blocks of questions sharing a subject or a question text (shared_core.stats.paired.bootstrap_ci)."""

from __future__ import annotations

import math

from shared_core.stats.paired import bootstrap_ci

from collections import Counter

from .method import ABSTAIN, CONTAINED, EXACT, NAMED, NO_OPTIONS, OTHER, SEVERAL, SINGLE, method_answers
from .scoring import is_refusal, main_correct, strict_correct
from .selector import KEYS as FORWARD_KEYS, forward_pick

METRICS = ("main_text", "strict_text", "main_answer", "strict_answer")
ANSWER_METRICS = ("main_answer", "strict_answer")
FORWARD_SIDES = {k: k.replace("forward_", "fwd_") for k in FORWARD_KEYS}  # forward_sum -> fwd_sum (column prefix)
SIDES = {"method": METRICS, **{p: ANSWER_METRICS for p in FORWARD_SIDES.values()}}
HOWS = (EXACT, CONTAINED, ABSTAIN, SEVERAL, OTHER, SINGLE, NO_OPTIONS)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else math.nan


def question_row(q: dict, greedy_text: str, greedy_answers: list[str], greedy_resolved: bool, options: list[dict],
                 choices: list[dict], candidates: list[dict]) -> dict:
    """One question's scores (module docstring). ``greedy_answers``: the judge's answers of the greedy reply, in order
    ([] for no answer); on main the direct answer counts when any of them holds a gold, as the prior work scores the
    whole reply (the user, 2026-12-09: "one score as the prior work's"); on strict only the first counts (designdoc,
    Open 7, decided at evaluation); ``greedy_resolved``: False while the judge left the reply unsure (its answer-channel
    scores are null);
    ``candidates``: the answer run's candidates of the text (the options are built from them): candidate 0 (the greedy start),
    to count how often the direct answer differs from it, and their forward scores for the order-free selector
    (selector.py; fwd_sum_* and fwd_mean_*, the answer channel only: the selector writes no text; no option scores 0)."""
    golds = q["answers"]
    candidate0 = candidates[0]["text"] if candidates else None
    picks = {p: forward_pick(options, candidates, k) for k, p in FORWARD_SIDES.items()}
    answers = method_answers(options, choices)
    named = [a["option"]["text"] if a["how"] in NAMED else None for a in answers]
    g_ans = greedy_answers[0] if greedy_resolved and greedy_answers else None
    return {
        "qid": q["qid"], "source": q["source"], "relation": q["relation"], "s_pop": q["s_pop"],
        "subject_key": q["subject_key"], "question": q["question"], "n_options": len(options),
        "method_how": [a["how"] for a in answers], "method_written": [a["written"] for a in answers],
        "method_order": [a["order"] for a in answers],
        "method_option": [a["option"]["option"] if a["option"] else None for a in answers],
        "method_position": [a["position"] for a in answers], "method_n_shown": [a["n_shown"] for a in answers],
        "greedy_text": greedy_text, "greedy_answer": greedy_answers[0] if greedy_answers else None,
        "greedy_answers": list(greedy_answers), "greedy_resolved": greedy_resolved,
        "greedy_refusal": is_refusal(greedy_text),
        "greedy_is_candidate0": None if candidate0 is None else greedy_text == candidate0,
        "greedy_main_text": float(main_correct(greedy_text, golds)),
        "greedy_strict_text": float(strict_correct(greedy_text, golds)),
        "greedy_main_answer": float(any(main_correct(a, golds) for a in greedy_answers)) if greedy_resolved else None,
        "greedy_strict_answer": float(strict_correct(g_ans or "none", golds)) if greedy_resolved else None,
        "method_main_text": _mean([float(main_correct(a["written"] or "", golds)) for a in answers]),
        "method_strict_text": _mean([float(strict_correct(a["written"] or "", golds)) for a in answers]),
        "method_main_answer": _mean([float(main_correct(n, golds)) if n else 0.0 for n in named]),
        "method_strict_answer": _mean([float(strict_correct(n, golds)) if n else 0.0 for n in named]),
        **{k: v for p, o in picks.items() for k, v in (
            (f"{p}_option", o["option"] if o else None), (f"{p}_text", o["text"] if o else None),
            (f"{p}_main_answer", float(main_correct(o["text"], golds)) if o else 0.0),
            (f"{p}_strict_answer", float(strict_correct(o["text"], golds)) if o else 0.0))},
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


def groups(rewritten: set[str]) -> dict:
    """The groups of the summary; ``rewritten``: the PopQA ids LongTailQA rewrote (its 460)."""
    pid = lambda r: r["qid"].split(":", 1)[1]
    return {
        "popqa": lambda r: r["source"] == "popqa",
        "popqa-disamb": lambda r: r["source"] == "popqa-disamb",
        "entityqa": lambda r: r["source"] == "entityqa",
        "witqa": lambda r: r["source"] == "witqa",
        "popqa s_pop<100": lambda r: r["source"] == "popqa" and r["s_pop"] < 100,
        "longtailqa (939 + 460)": lambda r: r["source"] == "popqa-disamb" or (
            r["source"] == "popqa" and r["s_pop"] < 100 and pid(r) not in rewritten),
    }


def summary(rows: list[dict], n_boot: int, seed: int, level: float, rewritten: set[str]) -> list[dict]:
    """Per group, side (the method; the forward-score selectors, answer channel only) and metric: n (questions with
    both scores), greedy, the side's mean, diff (side minus greedy) and its interval over blocks."""
    blocks = blocks_of(rows)
    out = []
    for group, keep in groups(rewritten).items():
        idx = [i for i, r in enumerate(rows) if keep(r)]
        for side, metrics in SIDES.items():
            for m in metrics:
                pairs = [(rows[i][f"greedy_{m}"], rows[i][f"{side}_{m}"], blocks[i]) for i in idx
                         if rows[i][f"greedy_{m}"] is not None and not math.isnan(rows[i][f"{side}_{m}"])]
                d = [b - a for a, b, _ in pairs]
                lo, hi = bootstrap_ci(d, n_boot, seed, level, blocks=[k for _, _, k in pairs]) if pairs else (math.nan, math.nan)
                out.append({"group": group, "side": side, "metric": m, "n": len(pairs),
                            "greedy": _mean([a for a, _, _ in pairs]), "side_mean": _mean([b for _, b, _ in pairs]),
                            "diff": _mean(d), "ci_low": lo, "ci_high": hi})
    return out


def counts(rows: list[dict], rewritten: set[str]) -> list[dict]:
    """Per group (designdoc, evaluate "Also reported"): questions; the shares of direct answers that are refusals, that
    the judge left unsure, that differ from the answer run's candidate 0; and the shares of the method's answers (over
    its orders) of each kind: exact, contained, abstain, several, other, single, no_options."""
    out = []
    for group, keep in groups(rewritten).items():
        sel = [r for r in rows if keep(r)]
        hows = Counter(h for r in sel for h in r["method_how"])
        n_how = sum(hows.values())
        c0 = [r["greedy_is_candidate0"] for r in sel if r["greedy_is_candidate0"] is not None]
        out.append({"group": group, "questions": len(sel),
                    "greedy_refusal": _mean([float(r["greedy_refusal"]) for r in sel]),
                    "greedy_unsure": _mean([float(not r["greedy_resolved"]) for r in sel]),
                    "greedy_differs_from_candidate0": _mean([float(not x) for x in c0]),
                    **{f"method_{h}": (hows[h] / n_how if n_how else math.nan) for h in HOWS}})
    return out


def positions(rows: list[dict]) -> list[dict]:
    """The check promised to the user (does the model keep taking the first option?): for every choice that names an
    option, its place in the order shown, counted per number of options shown, once per choice (questions sharing a
    text share its choices: each text is counted once): ``{"n_shown", "position", "choices", "share"}`` (share: of that
    n_shown's choices; with no position effect each place gets 1 / n_shown)."""
    tally: Counter = Counter()
    seen = set()
    for r in rows:
        if r["question"] in seen:
            continue
        seen.add(r["question"])
        for pos, n in zip(r["method_position"], r["method_n_shown"]):
            if pos is not None and n >= 2:
                tally[(n, pos)] += 1
    per_n = Counter()
    for (n, _), c in tally.items():
        per_n[n] += c
    return [{"n_shown": n, "position": p, "choices": c, "share": c / per_n[n]} for (n, p), c in sorted(tally.items())]
