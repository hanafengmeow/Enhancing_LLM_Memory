"""The topic-association rival (docs/discussions/codex/design/2026-11-17_codex_reply_value_read.md, section 5): when a
push recovers a true author a on question q, does it also make the model name a on other questions of the same field,
where a is not an author? A generic shift toward central figures would raise those off-target mentions too; a
subject-specific recovery would not.

For each recovered identity (q, a) of the push (a matched in the pushed answer, not in the baseline answer) and every
other tune question q' of the same field: whether the baseline answer and the pushed answer to q' name a (by the key
"initial. surname"), kept apart when a is a true author of q' too (a genuine co-author elsewhere, not an error).
Two comparison sets, fixed from titles before any name is read: every other question of the same field (broad), and the
``n_near`` questions of the same field whose titles share the most content words with q's (narrow; Jaccard over
lower-case words of 4 letters or more, ties by paper id). Evaluator-side only: it measures the model's own
associations, not real-world prominence.
"""

from __future__ import annotations

import re

from shared_core.authorship.metrics.panel import answer_matches, copies
from shared_core.authorship.names import author_keys, initial_surname, shown_key

_WORD = re.compile(r"[a-z]{4,}")


def title_words(title: str) -> set[str]:
    return set(_WORD.findall(title.lower()))


def nearest(papers: dict[str, dict], q: str, n: int) -> list[str]:
    """The ``n`` other questions of q's field whose titles are most similar to q's (Jaccard of title words)."""
    w = title_words(papers[q]["title"])
    sim = []
    for o, p in papers.items():
        if o == q or p["field"] != papers[q]["field"]:
            continue
        v = title_words(p["title"])
        sim.append((-(len(w & v) / len(w | v)) if w | v else 0.0, o))
    return [o for _, o in sorted(sim)[:n]]


def name_keys(text: str, finish_reason: str | None) -> set[str]:
    """The keys of every name an answer writes."""
    return {shown_key(initial_surname(n)) for n in answer_matches([], text, finish_reason)["names"]}


def recovered(gold: list[str], base: tuple, push: tuple) -> set[str]:
    """Keys of the model's names that match, under the push, a true author the baseline does not name. A true author
    is one copy in the true list (the panel's ``copies``): when the list holds a string twice and the baseline names one
    copy, the push's second match of that string is recovered."""
    b = set(copies(t for _, t in answer_matches(gold, *base)["pairs"]))
    pairs = answer_matches(gold, *push)["pairs"]
    return {shown_key(initial_surname(n)) for (n, _), copy in zip(pairs, copies(t for _, t in pairs)) if copy not in b}


def recurrence(papers: dict[str, dict], base: dict[str, tuple], push: dict[str, tuple], n_near: int) -> list[dict]:
    """One row per recovered identity: its question, key, and over the other questions of the same field the number
    named by the baseline and by the push, apart for questions where the key is also a true author."""
    keys_base = {q: name_keys(*base[q]) for q in base}
    keys_push = {q: name_keys(*push[q]) for q in push}
    true_keys = {q: author_keys(papers[q]["authors"]) for q in papers}
    rows = []
    for q, p in papers.items():
        if q not in base or q not in push:
            continue
        near = [o for o in nearest(papers, q, n_near) if o in base and o in push]
        for a in sorted(recovered(p["authors"], base[q], push[q])):
            others = [o for o in papers if o != q and papers[o]["field"] == p["field"] and o in base and o in push]
            off = [o for o in others if a not in true_keys[o]]
            co = [o for o in others if a in true_keys[o]]
            near_off = [o for o in near if a not in true_keys[o]]
            rows.append({"paper_id": q, "group": p["group"], "citation_bin": p["citation_bin"], "key": a,
                         "field_questions": len(off), "base_off": sum(a in keys_base[o] for o in off),
                         "push_off": sum(a in keys_push[o] for o in off), "near_questions": len(near_off),
                         "base_near": sum(a in keys_base[o] for o in near_off), "push_near": sum(a in keys_push[o] for o in near_off),
                         "coauthor_questions": len(co), "base_co": sum(a in keys_base[o] for o in co),
                         "push_co": sum(a in keys_push[o] for o in co)})
    return rows
