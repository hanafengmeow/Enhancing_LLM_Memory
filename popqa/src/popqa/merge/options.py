"""The options of one question text (docs/designdoc.md, merge): every candidate the judge labelled answer gives its
answer; answers with the same normal form are one option; an option is shown as the spelling most of its candidates
wrote (a tie: the one written first), white space collapsed and a "; " inside it written ", " (the choice question
separates options with "; "); options are ordered by how many candidates give them, then by their first candidate.

Example (invented): candidates "Paris", "paris.", "Lyon", "The answer is Paris." (unsure), "I don't know" (no_answer)
-> options "Paris" (candidates 0, 1) and "Lyon" (2); one candidate unsure."""

from __future__ import annotations

from collections import Counter

from ..common.normal import normal_form
from ..judge.rules import ANSWER, UNSURE


def shown(spelling: str) -> str:
    return " ".join(spelling.replace("; ", ", ").replace(";", ",").split())


def options_of(verdict: dict) -> dict:
    """The merge row of one text (results.OPTION_ROW_COLUMNS) from its judge verdict row."""
    groups: dict[str, list[tuple[int, str]]] = {}
    for i, (lab, ans) in enumerate(zip(verdict["labels"], verdict["answers"])):
        if lab == ANSWER and ans is not None and normal_form(ans):
            groups.setdefault(normal_form(ans), []).append((i, ans))
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[1][0][0]))
    options = []
    for n, (key, members) in enumerate(ordered):
        counts = Counter(s for _, s in members)
        first = {s: i for i, s in reversed(members)}
        best = max(counts, key=lambda s: (counts[s], -first[s]))
        options.append({"option": n, "text": shown(best), "normal": key, "candidates": [i for i, _ in members],
                        "spellings": [[s, counts[s]] for s in sorted(counts, key=lambda s: (-counts[s], first[s]))]})
    return {"text_id": verdict["text_id"], "n_candidates": verdict["n_candidates"],
            "n_unsure": sum(1 for l in verdict["labels"] if l == UNSURE), "options": options}
