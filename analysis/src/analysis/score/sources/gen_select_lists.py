"""Source ``gen_select_lists``: the list question of gen-select (gen_select/, question ``lists``). The options of a
paper are its own distinct author lists (the top k of a ranking rule of its group run); in each order of the question
the model writes ONE option number; the method's answer in an order is the author list behind the number it wrote, the
empty answer where it wrote no number of the question. The reading is the forced-starts list question's own
(starts_choice.evaluate.results.chosen_options, option_answer: the reply stripped is one ASCII number within 1..n),
so the two list questions are read by one code. A paper that was not asked (fewer than two lists) answers with its one
list, or with nothing: one answer.

An option's names are the names the question showed (gen_select.choose.results.option_names), joined by "; "
(shared_core.authorship.lists.SHOWN_JOIN): a complete answer, never cut.

The section of the experiment file: rows/gen_select_rows.py's keys. ``load`` returns what sources/starts_lists.py
documents; its ``settings`` hold the runs, the question and ``replies`` (REPLY_COUNTS). Refused: what
rows/gen_select_rows.py refuses.
"""

from __future__ import annotations

from starts_choice.evaluate.results import chosen_options, option_answer

from ..answers import NO_READER, Answer
from ..rows import gen_select_rows

KIND = "gen_select_lists"
KEYS = gen_select_rows.KEYS
QUESTION = "lists"
FINAL_ANSWER = NO_READER
READING = "the list behind the number the model wrote (the reply is one number of the question), else the empty answer"
REPLY_COUNTS = {"replies": "replies read (one an order of every paper asked)",
                "numbers": "replies that are one number of the question",
                "no_number": "replies that are no number of the question (other text, a number out of range): the empty answer"}

check_section = gen_select_rows.check_section


def load(spec: dict, model: str) -> dict:
    rows = gen_select_rows.load_rows(spec, model, QUESTION)
    counts = dict.fromkeys(REPLY_COUNTS, 0)

    def read(questions: list[dict], names: dict[int, list[str]]) -> list[Answer]:
        options = [{"option": i, "names": n} for i, n in names.items()]
        chosen = chosen_options(options, questions)              # a paper not asked: its one option, or None
        counts["replies"] += len(questions)
        counts["no_number"] += sum(c is None for c in chosen) if questions else 0
        return [Answer(option_answer(options, c)) for c in chosen]

    answers = gen_select_rows.answers_by_paper(rows, read)
    counts["numbers"] = counts["replies"] - counts["no_number"]
    return gen_select_rows.source(KIND, rows, answers, {"reading": READING, "replies": counts})
