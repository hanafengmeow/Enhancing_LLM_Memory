"""One paper's answers grouped: names into people, answers into distinct author lists.

- Names: each answer split as the scores split it (shared_core.authorship.metrics.panel.answer_names: the prior
  work's splitter; the last name of an answer cut at the token limit is dropped). An answer with no name gives no list
  and is counted apart.
- People, as in the prior work: names with the same key, surname + first initial as the matcher compares two names at
  level 4 (shared_core.authorship.names.shown_key; middle names are not compared), are one person across answers.
  Within one answer two names with one key stay two people (a list is a multiset of keys).
- Lists: answers that name the same people (the same multiset of keys) are one list, the order of the names ignored,
  as in the scores. A list is shown as the model wrote it most often (a tie: the earliest answer).
- For the ranking rules: ``n_answers`` (answers that wrote the list), ``first_sample``, ``name_frequency`` (the mean,
  over the list's people, of the share of the k answers that name that person) and ``mean_logp`` (the mean over the
  list's answers of their mean log p per token, end token included; None without log p).
"""

from __future__ import annotations

from collections import Counter

from shared_core.authorship.metrics.panel import answer_names
from shared_core.authorship.names import shown_key

# The rules a group run records in run.json (designdoc Step 2), worded once here.
PEOPLE_RULE = "one person = the same shown_key (surname + first initial) across answers; two names with one key in one answer stay two"
LIST_RULE = "one list = the same multiset of people, name order ignored; shown as written most often, a tie: the earliest"
TIE_RULE = "every ranking ends with the list's first sample index: a tie goes to the list that came first"


def answer_logp(row: dict) -> float | None:
    """The mean log p per token of one answer, its end token included; None when the row has no log p."""
    logp = row.get("token_logp")
    if logp is None:
        return None
    every = list(logp) + ([row["end_logp"]] if row.get("end_logp") is not None else [])
    return sum(every) / len(every) if every else None


def group_paper(rows: list[dict], k: int) -> dict:
    """The groups of one paper's first ``k`` answers (``rows`` sorted by sample index, at least k of them)."""
    rows = rows[:k]
    no_names, lists, spellings = [], {}, {}
    person_answers: Counter = Counter()
    for row in rows:
        names = answer_names(row["text"], row["finish_reason"])
        if not names:
            no_names.append(row["sample_index"])
            continue
        keys = [shown_key(n) for n in names]
        person_answers.update(set(keys))
        for n, key in zip(names, keys):
            spellings.setdefault(key, {}).setdefault(n, []).append(row["sample_index"])
        lst = lists.setdefault(tuple(sorted(keys)), {"samples": [], "texts": Counter(), "logp": []})
        lst["samples"].append(row["sample_index"])
        lst["texts"][row["text"]] += 1
        lst["logp"].append(answer_logp(row))
    out = []
    for i, (people, lst) in enumerate(lists.items()):
        most = max(lst["texts"].values())
        shown = next(t for t in lst["texts"] if lst["texts"][t] == most)     # a tie: the earliest written
        logps = lst["logp"]
        out.append({"list_id": i, "people": list(people), "samples": lst["samples"], "n_answers": len(lst["samples"]),
                    "first_sample": lst["samples"][0], "shown_text": shown,
                    "name_frequency": sum(person_answers[p] for p in people) / len(people) / k,
                    "mean_logp": None if any(x is None for x in logps) else sum(logps) / len(logps)})
    return {"k": k, "no_name_samples": no_names, "lists": out,
            "people": [{"key": key, "spellings": spell} for key, spell in spellings.items()]}
