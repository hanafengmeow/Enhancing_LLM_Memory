"""One answer read into its names and scored against the true authors (README.md, the scoring steps): the same code
for a method's answer and for the greedy baseline, whatever the experiment.

    read_names     a leading "Answer:" removed; "none" is an answer with no names; the names as the core's panel splits
                   them (the last name of an answer cut at the token limit left out, "et al." left out); a name written
                   more than once kept once (starts_choice's rule); an item that is the word "none" is no name
    score_answer   the core's panel on those names: M (matched at levels L1-L4), H (written, matched to nobody or only
                   at L5), U (true authors not matched), strict M (L1-L3), and METRICS from them

Both, with METRICS and NO_VALUE, live in the core since 2026-12-16 (shared_core.authorship.metrics.answers: a step of
an experiment reads an answer as this analysis does) and are imported here under the same names. Nothing here splits
or matches a name itself: the splitter, the matcher and the levels are the panel's (shared_core.authorship.metrics.panel,
the prior work's code).
"""

from __future__ import annotations

from typing import NamedTuple

from shared_core.authorship.metrics.answers import METRICS, NO_VALUE, read_names, score_answer  # noqa: F401 (imported back)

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
