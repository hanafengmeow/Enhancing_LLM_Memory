"""One paper's answers grouped: names into people, answers into distinct author lists.

- Names, people and lists: shared_core.authorship.lists.group_answers (the names as the scores split them; the people
  by shared_core.authorship.people, the prior work's matcher, level 1-4, rule A; answers that name the same multiset
  of people are one list, shown as its most often written answer that stopped by itself, or, when all were cut, as
  the earliest answer's names joined with "; "). The rule lives in the core since 2026-11-30 (starts_choice groups
  its answers the same way); this module adds what the ranking rules read. An answer with no name gives no list and
  is counted apart (``no_name_samples``).
- For the ranking rules: ``n_answers`` (answers that wrote the list), ``first_sample`` (the tie rule),
  ``name_frequency`` (the mean, over the list's people, of the share of the k answers that name that person),
  ``mean_logp`` (rankings/probability.score) and ``total_logp`` (rankings/total_probability.score; both null without
  log p), written for every list whatever rules the run names; and for every person ``n_answers`` (the answers, of the
  k, that name the person; an answer naming the person twice counts once) and ``total_logp`` (the same score over
  those answers), for the people's rules (people_rankings/).
"""

from __future__ import annotations

from shared_core.authorship.lists import LIST_RULE, SHOWN_JOIN, group_answers  # noqa: F401  (the rules a group run records)

from .rankings import probability, total_probability

# The rule a group run records in run.json beside the core's LIST_RULE and PEOPLE_RULE (designdoc Step 2).
TIE_RULE = "every ranking ends with the list's first sample index: a tie goes to the list that came first"


def group_paper(rows: list[dict], k: int) -> dict:
    """The groups of one paper's first ``k`` answers (``rows`` sorted by sample index, at least k of them: a complete
    sample run holds every index, shared_core.common.answer_runs.batches, and run_group checks n_samples >= k)."""
    rows = rows[:k]
    grouped = group_answers([(row["text"], row["finish_reason"]) for row in rows])
    no_names = [row["sample_index"] for row, names in zip(rows, grouped["names"]) if not names]
    naming: dict[int, list[dict]] = {}                 # person -> the answers that name the person, each once
    written: dict[int, dict[str, list[int]]] = {}
    for row, names in zip(rows, grouped["names"]):
        people = [grouped["person_of"][n] for n in names]
        for p in dict.fromkeys(people):
            naming.setdefault(p, []).append(row)
        for n, p in zip(names, people):
            written.setdefault(p, {}).setdefault(n, []).append(row["sample_index"])
    out = []
    for i, lst in enumerate(grouped["lists"]):
        answers = [rows[j] for j in lst["members"]]
        samples = [row["sample_index"] for row in answers]
        people = lst["people"]
        out.append({"list_id": i, "people": people, "samples": samples, "n_answers": len(samples),
                    "first_sample": samples[0], "shown_text": lst["shown_text"],
                    "name_frequency": sum(len(naming[p]) for p in people) / len(people) / k,
                    "mean_logp": probability.score(answers),
                    "total_logp": total_probability.score(answers)})
    return {"k": k, "no_name_samples": no_names, "lists": out,
            "people": [{"person": p, "name": next(iter(spell)), "spellings": spell, "n_answers": len(naming[p]),
                        "total_logp": total_probability.score(naming[p])} for p, spell in sorted(written.items())]}
