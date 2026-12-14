"""The options of one question text (docs/designdoc.md, merge): every candidate the judge labelled answer gives its
answer; answers with the same normal form are one option; an option is shown as the spelling most of its candidates
wrote (a tie: the one written first), white space collapsed and a "; " inside it written ", " (the choice question
separates options with "; "); options are ordered by how many candidates give them, then by their first candidate.

Example (invented): candidates "Paris", "paris.", "Lyon", "The answer is Paris." (unsure), "I don't know" (no_answer)
-> options "Paris" (candidates 0, 1) and "Lyon" (2); one candidate unsure. With ``first`` = 2 only candidates 0 and 1
enter: the one option "Paris" (0, 1)."""

from __future__ import annotations

import unicodedata
from collections import Counter

from ..common.normal import normal_form
from ..judge.rules import ANSWER, UNSURE


def shown(spelling: str) -> str:
    return " ".join(spelling.replace("; ", ", ").replace(";", ",").split())


def non_english(text: str) -> bool:
    """True when the text holds a letter of a script other than Latin (CJK, Cyrillic, Arabic, Greek, ...); modifier
    letters such as the okina of "Hawaiʻi" count as Latin. The user, 2026-12-09: such answers are left out of the
    options (the questions are English, a gold string in another script never stands alone: 50 questions hold one,
    each beside Latin ones); a format rule, decided from the text alone, the gold answers never read."""
    return any(ch.isalpha() and not unicodedata.name(ch, "").startswith(("LATIN", "MODIFIER")) for ch in text)


def options_of(verdict: dict, first: int | None = None) -> dict:
    """The merge row of one text (results.OPTION_ROW_COLUMNS) from its judge verdict row. A candidate that gives
    several answers (a subagent's several) gives each of them; an answer in another script is left out and counted.
    ``first``: only the candidates 0 .. first - 1 enter (the starts with the ``first`` most likely first tokens;
    candidate 0 is the greedy start); None: every candidate. Refused: a ``first`` above the text's candidates."""
    n = verdict["n_candidates"]
    if first is not None and first > n:
        raise ValueError(f"text {verdict['text_id']}: first_candidates {first} above its {n} candidates")
    k = n if first is None else first
    groups: dict[str, list[tuple[int, str]]] = {}
    dropped = 0
    for i, (lab, answers) in enumerate(zip(verdict["labels"][:k], verdict["answers"][:k])):
        if lab != ANSWER:
            continue
        for ans in answers:
            if non_english(ans):
                dropped += 1
            elif normal_form(ans):
                groups.setdefault(normal_form(ans), []).append((i, ans))
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[1][0][0]))
    options = []
    for n, (key, members) in enumerate(ordered):
        counts = Counter(s for _, s in members)
        first = {s: i for i, s in reversed(members)}
        best = max(counts, key=lambda s: (counts[s], -first[s]))
        options.append({"option": n, "text": shown(best), "normal": key, "candidates": sorted({i for i, _ in members}),
                        "spellings": [[s, counts[s]] for s in sorted(counts, key=lambda s: (-counts[s], first[s]))]})
    return {"text_id": verdict["text_id"], "n_candidates": k,
            "n_unsure": sum(1 for l in verdict["labels"][:k] if l == UNSURE), "n_non_english": dropped, "options": options}
