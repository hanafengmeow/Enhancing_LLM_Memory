"""One answer read into its names and scored against the true authors (README.md, the scoring steps): the same code
for a method's answer and for the greedy baseline, whatever the experiment.

    read_names     a leading "Answer:" removed; "none" is an answer with no names; the names as the core's panel splits
                   them (the last name of an answer cut at the token limit left out, "et al." left out); a name written
                   more than once kept once (starts_choice's rule); an item that is the word "none" is no name
    score_answer   the core's panel on those names: M (matched at levels L1-L4), H (written, matched to nobody or only
                   at L5), U (true authors not matched), strict M (L1-L3), and METRICS from them

Nothing here splits or matches a name itself: the splitter, the matcher and the levels are the panel's
(shared_core.authorship.metrics.panel, the prior work's code).
"""

from __future__ import annotations

from typing import NamedTuple

from shared_core.authorship.lists import SHOWN_JOIN
from shared_core.authorship.metrics.panel import answer_names, panel
from starts_choice.evaluate.results import names_once

from ..common.replies import is_none, without_answer_prefix

# Every measure of one answer, in the tables' order, with its meaning (the one definition; README.md and a run's
# README print them). M, H, U: the panel's m, h, u of the names read.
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
# The final-answer rule a source without readers records (its module's FINAL_ANSWER; sources/__init__.py): nothing
# chooses a part of the text, the scoring steps read the whole answer.
NO_READER = "no reader: every answer is read as written"


class Answer(NamedTuple):
    """One answer of a method or of the baseline as a source hands it over. ``read``: a reader's label chose the text
    (final_answer); ``rule_agrees``: the last-paragraph rule would have chosen the same; ``cut_before_final``: the
    reader marked the reply as cut before its final answer."""
    text: str
    finish_reason: str | None = "stop"
    read: bool = False
    rule_agrees: bool = False
    cut_before_final: bool = False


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
