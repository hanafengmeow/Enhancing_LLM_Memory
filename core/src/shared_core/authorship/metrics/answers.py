"""The final answer of the names question read into its names and scored against the true authors: one set of rules
for every method's answer and for the greedy baseline, whatever the experiment (moved here unchanged on 2026-12-16
from analysis.common.replies, analysis.score.answers and starts_choice.evaluate.results, which import them back, so
that a step of an experiment and the score analysis read an answer the same way).

    without_answer_prefix   a leading "Answer:" is no part of the answer: "Answer: A; B" -> "A; B"
    is_none                 the reply "none" (the names question lets the model write it): an answer with no names,
                            never a made-up name called "none"
    names_once              a name written more than once kept once, at its first place (starts_choice's lists rule)
    read_names              "Answer:" removed; "none" is an answer with no names; the names as the panel splits them
                            (the last name of an answer cut at the token limit left out, "et al." left out); each once;
                            an item that is the word "none" is no name
    score_answer            the panel on those names: M (matched at levels L1-L4), H (written, matched to nobody or
                            only at L5), U (true authors not matched), strict M (L1-L3), and METRICS from them
    matched_gold_indices    the rows of the true list behind that M (the matcher's gt_index of the same pairs)
    transitions             two answers' matched rows compared: retained, recovered, lost

Nothing here splits or matches a name itself: the splitter, the matcher and the levels are the panel's (panel.py, the
prior work's code). The rows are the matcher's assignment, not a verified identity: ["A. Lee", "Ann Lee"] answered
"Ann Lee" matches row 0, the first true author the name fits.
"""

from __future__ import annotations

import re

from ..lists import SHOWN_JOIN
from ..questions.numbered import one_line
from .panel import answer_names, matched_rows, panel

_PREFIX = re.compile(r"^\s*answer\s*:\s*", re.IGNORECASE)
_NONE = re.compile(r"""^["'‘’“”]?none["'‘’“”]?\.?$""", re.IGNORECASE)

# Every measure of one answer, in the tables' order, with its meaning (the one definition; the score analysis's
# README and a run's README print them). M, H, U: the panel's m, h, u of the names read.
METRICS = {
    "m": "true authors named (M: names matched to a true author at levels L1-L4)",
    "h": "made-up names (H: names written that match no true author, or only at level L5, the surname alone)",
    "u": "true authors not named (U)",
    "names": "names written, each once (M + H)",
    "m_strict": "true authors named at levels L1-L3 (strict M: surname + first initial alone, L4, is not enough)",
    "coverage": "M / (M + U): the share of the true authors named (the panel's info)",
    "recall": "M / (M + H + U): the prior work's recall accuracy, 1 - HR2",
    "precision": "M / (M + H): the share of the names written that are true authors; no value for an answer without "
                 "names (left out of every mean; the papers left out are counted)",
    "f1": "2M / (2M + H + U)",
    "perfect": "1 when every true author is named and no name is made up (H = 0 and U = 0), else 0",
    "any": "1 when at least one true author is named (M >= 1), else 0",
    "first_author": "1 when the paper's first true author is matched by a name anywhere in the answer, else 0",
    "no_names": "1 when the answer has no names (M + H = 0: 'none', a refusal, an empty or wholly cut answer), else 0",
}
NO_VALUE = None                               # precision of an answer without names
TRANSITIONS = ("retained", "recovered", "lost")


def without_answer_prefix(text: str | None) -> str:
    """The reply without surrounding white space and without a leading "Answer:" (any case)."""
    return _PREFIX.sub("", text or "", count=1).strip()


def is_none(text: str | None) -> bool:
    """True for the reply "none": the word alone, any case, with or without quotes, a final full stop or a leading
    "Answer:". "None of the above" and "A; none" are not it."""
    return bool(_NONE.match(without_answer_prefix(text)))


def names_once(names: list[str]) -> list[str]:
    """Names with each one once, at its first place (lists step, REPEAT_RULE): the same name is the same text once it
    is on one line with single spaces and without a final full stop; two spellings of one person stay two names."""
    return list(dict.fromkeys(one_line(n) for n in names))


def read_names(text: str | None, finish_reason: str | None) -> list[str]:
    """The names of an answer, each once, in the order written (module docstring).

    Worked examples: "Answer: Ann Lee; Bo Park; Ann Lee" -> Ann Lee, Bo Park. "none" -> no names. "Ann Lee; Bo Park;
    Cy Di" cut at the token limit -> Ann Lee, Bo Park (the unfinished last name is dropped; "Ann Lee; Bo Park;" keeps
    both: it ends in a separator)."""
    body = without_answer_prefix(text)
    if is_none(body):
        return []
    return [n for n in names_once(answer_names(body, finish_reason)) if not is_none(n)]


def score_answer(authors: list[str], text: str | None, finish_reason: str | None) -> dict:
    """METRICS of one answer against the paper's true authors. A paper without a true author is refused.

    Worked example: 4 true authors; the answer names 1 of them and 2 made-up names: M 1, H 2, U 3, names 3; coverage
    1/4 = 0.25, recall 1/6 = 0.167, precision 1/3 = 0.333, f1 2/7 = 0.286; perfect 0, any 1."""
    if not authors:
        raise ValueError("a paper with no true author")
    p = panel(authors, SHOWN_JOIN.join(read_names(text, finish_reason)))     # complete: the cut rule was applied above
    m, h, u = p["m"], p["h"], p["u"]
    return {"m": m, "h": h, "u": u, "names": m + h, "m_strict": p["m_strict"], "coverage": m / (m + u), "recall": m / (m + h + u),
            "precision": m / (m + h) if m + h else NO_VALUE, "f1": 2 * m / (2 * m + h + u), "perfect": int(h == 0 and u == 0),
            "any": int(m >= 1), "first_author": p["first_author_anywhere"], "no_names": int(m + h == 0)}


def matched_gold_indices(authors: list[str], text: str | None, finish_reason: str | None) -> list[int]:
    """The rows of ``authors`` that ``score_answer``'s M counts: the same names read, the same panel call, the
    matcher's own pairs (levels L1-L4; an L5 pair is no match), in the matcher's pair order (not sorted here), each
    row once, as many as M; two equal strings of the true list are two rows. A paper without a true author is
    refused, as in ``score_answer``.

    Worked example: ["Wei Wang", "Bo Li", "Wei Wang", "W. Wang"] answered "Wei Wang; W. Wang" -> [0, 2]."""
    if not authors:
        raise ValueError("a paper with no true author")
    return matched_rows(authors, SHOWN_JOIN.join(read_names(text, finish_reason)))


def transitions(greedy: list[int], selected: list[int]) -> dict:
    """Two answers' matched rows (``matched_gold_indices``) compared as sets of rows: ``retained`` in both,
    ``recovered`` only in the selected answer's, ``lost`` only in the greedy answer's; each sorted. So retained + lost
    is the greedy answer's M, retained + recovered the selected answer's, and recovered - lost the difference.

    Worked example: greedy [0, 2, 3], selected [2, 3, 5] -> retained [2, 3], recovered [5], lost [0]."""
    g, s = set(greedy), set(selected)
    return dict(zip(TRANSITIONS, (sorted(g & s), sorted(s - g), sorted(g - s))))
