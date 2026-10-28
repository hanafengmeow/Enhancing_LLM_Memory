"""One paper's answers grouped: names into people, answers into distinct author lists.

- Names: each answer split as the scores split it (shared_core.authorship.metrics.panel.answer_names: the prior
  work's splitter; the last name of an answer cut at the token limit is dropped). An answer with no name gives no list
  and is counted apart (``no_name_samples``).
- People: people.py (the prior work's matcher, level 1-4, rule A). Within one answer two names of one person stay two
  (a list is a multiset of people), as the scores count every name written.
- Lists: answers that name the same people (the same multiset) are one list, the order of the names ignored, as in the
  scores. Its ``shown_text`` (what Step 3 puts in the question) is the text of one of its answers that the model ended
  itself (finish_reason stop), the one written most often (a tie: the earliest), so no option ends in a name cut at the
  token limit (the user, 2026-10-28: Q1); when every answer of the list was cut, its earliest answer's names joined
  with "; " (the cut last name is already left out).
- For the ranking rules: ``n_answers`` (answers that wrote the list), ``first_sample`` (the tie rule),
  ``name_frequency`` (the mean, over the list's people, of the share of the k answers that name that person) and
  ``mean_logp`` (rankings/probability.score; null without log p), written for every list whatever rules the run names.
"""

from __future__ import annotations

from collections import Counter

from shared_core.authorship.metrics.panel import answer_names

from .people import assign_people
from .rankings import probability

# The rules a group run records in run.json (designdoc Step 2), worded once here (PEOPLE_RULE: people.py).
LIST_RULE = ("one list = the same multiset of people, name order ignored; shown as its answer that stopped by itself "
             "written most often (a tie: the earliest), or, when all were cut, the earliest answer's names joined by '; '")
TIE_RULE = "every ranking ends with the list's first sample index: a tie goes to the list that came first"
SHOWN_JOIN = "; "


def group_paper(rows: list[dict], k: int) -> dict:
    """The groups of one paper's first ``k`` answers (``rows`` sorted by sample index): its sample indices 0..k-1,
    every one of them, else ValueError (a paper with fewer answers, or a gap, is never grouped from fewer)."""
    rows = rows[:k]
    if [row["sample_index"] for row in rows] != list(range(k)):
        raise ValueError(f"paper {rows[0].get('paper_id') if rows else None}: sample indices "
                         f"{[row['sample_index'] for row in rows]}, the first k = {k} must be 0..{k - 1}")
    named = [(row, answer_names(row["text"], row["finish_reason"])) for row in rows]
    no_names = [row["sample_index"] for row, names in named if not names]
    named = [(row, names) for row, names in named if names]
    spellings = list(dict.fromkeys(n for _, names in named for n in names))      # in the order written
    person_of = dict(zip(spellings, assign_people(spellings)))
    person_answers: Counter = Counter()
    written: dict[int, dict[str, list[int]]] = {}
    lists: dict[tuple, list] = {}
    for row, names in named:
        people = [person_of[n] for n in names]
        person_answers.update(set(people))
        for n, p in zip(names, people):
            written.setdefault(p, {}).setdefault(n, []).append(row["sample_index"])
        lists.setdefault(tuple(sorted(people)), []).append((row, names))
    out = []
    for i, (people, answers) in enumerate(lists.items()):
        samples = [row["sample_index"] for row, _ in answers]
        out.append({"list_id": i, "people": list(people), "samples": samples, "n_answers": len(samples),
                    "first_sample": samples[0], "shown_text": _shown(answers),
                    "name_frequency": sum(person_answers[p] for p in people) / len(people) / k,
                    "mean_logp": probability.score([row for row, _ in answers])})
    return {"k": k, "no_name_samples": no_names, "lists": out,
            "people": [{"person": p, "name": next(iter(spell)), "spellings": spell} for p, spell in sorted(written.items())]}


def _shown(answers: list[tuple[dict, list[str]]]) -> str:
    """The list's shown text (module docstring): its most often written stopped answer, else the earliest's names."""
    stopped = Counter(row["text"] for row, _ in answers if row["finish_reason"] == "stop")
    if not stopped:
        return SHOWN_JOIN.join(answers[0][1])
    most = max(stopped.values())
    return next(t for t in stopped if stopped[t] == most)               # a Counter keeps the order first written
