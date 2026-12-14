"""Source ``gen_select_names``: the names question of gen-select (gen_select/, question ``names``). The options of a
paper are its own candidate names (the top k people of a ranking rule of its group run), numbered; in each order of
the question the model writes the numbers of every name it takes for an author, or "none". The method's answer in an
order (rows/numbered_replies.py, the rule and its worked examples):

    "none"               no names
    a list of numbers    the names the question showed behind the numbers (gen_select.choose.results.option_names),
                         each option once, in the order written, joined by "; ": a complete answer. A number that is
                         no number of the question stands for nothing; a list cut at the token limit loses its last
                         number first, unless it ends in a separator
    any other reply      the reply as written, with its own finish reason: the common scoring steps read whatever
                         names it holds (the model wrote names instead of numbers)

A paper that was not asked (no name to show) answers with nothing: one answer without names. No reader's label is
used: a reply is numbers, not a text with paragraphs.

The section of the experiment file: rows/gen_select_rows.py's keys. ``load`` returns what sources/starts_lists.py
documents; its ``settings`` hold the runs, the question and ``replies`` (numbered_replies.COUNTS). Refused: what
rows/gen_select_rows.py refuses.
"""

from __future__ import annotations

from shared_core.authorship.lists import SHOWN_JOIN

from ..answers import NO_READER, Answer
from ..rows import gen_select_rows
from ..rows.numbered_replies import NUMBER_RULE, OTHER, NumberedReply, read_numbers, reply_counts

KIND = "gen_select_names"
KEYS = gen_select_rows.KEYS
QUESTION = "names"
FINAL_ANSWER = f"{NO_READER} (a reply that is neither numbers nor 'none' is scored as written)"

check_section = gen_select_rows.check_section


def reply_answer(question: dict, reply: NumberedReply, names: dict[int, list[str]]) -> Answer:
    """The answer of one row ``question`` read as ``reply``: the shown names behind its numbers (number x is option
    ``shown[x - 1]``), or the reply as written when it is other text."""
    if reply.form == OTHER:
        return Answer(question["generated_text"], question["finish_reason"])
    return Answer(SHOWN_JOIN.join(n for x in reply.numbers for n in names[question["shown"][x - 1]]))


def load(spec: dict, model: str) -> dict:
    rows = gen_select_rows.load_rows(spec, model, QUESTION)
    replies: list[NumberedReply] = []

    def read(questions: list[dict], names: dict[int, list[str]]) -> list[Answer]:
        if not questions:
            return [Answer("")]                                  # not asked: no name to show
        mine = [read_numbers(q["generated_text"], q["finish_reason"], q["n_options"]) for q in questions]
        replies.extend(mine)
        return [reply_answer(q, r, names) for q, r in zip(questions, mine)]

    answers = gen_select_rows.answers_by_paper(rows, read)
    return gen_select_rows.source(KIND, rows, answers, {"reading": NUMBER_RULE, "replies": reply_counts(replies)})
