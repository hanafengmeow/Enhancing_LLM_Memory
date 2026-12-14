"""sources/gen_select_names.py: per order the names the question showed behind the numbers the model wrote; "none" is
no names; other text is handed over as written; a cut number list loses its last number; a paper not asked answers
with nothing; the run is scored end to end against the stored greedy answer."""

import pytest
from gen_select_runs import LISTS, PAPER_TABLE
from shared_core.common.runs import UpstreamError
from starts_runs import IDS

from analysis.score.rows.numbered_replies import COUNTS, read_numbers
from analysis.score import pipeline
from analysis.score.answers import Answer
from analysis.score.sources import gen_select_names

SPEC = {"folder": "gen_select", "choose_run": "choose/c", "paper_table": PAPER_TABLE}
PEOPLE = {**LISTS, "p6": []}                   # p6's answers named nobody: no name to show, not asked
# Three options a paper (its top 3 people, in the order first written), two orders: order 0 shows them as ranked,
# order 1 rotated by one (number 1 = person 1). p1's people: 0 Zed Nobody, 1 Ann Lee, 2 Bo Park (3 Cy Diaz not shown).
REPLIES = {"p1": ["2, 3",                      # Ann Lee; Bo Park
                  "Answer: 3; 1, 9, 3"],       # rotated: 3 = Zed Nobody, 1 = Ann Lee; 9 is no number; the second 3 counts once
           "p2": ["none", "1"],                # no names; rotated: 1 = Eve Stone (shown without its final full stop)
           "p3": [("1, 2, 3", "length"),       # cut: the last number may be unfinished: Flo Ward; Gus Hill
                  ("1, 2,", "length")],        # cut after a separator, rotated: Gus Hill; Ned Stray
           "p4": ["Hal Young"],                # one name to show, one order; the model wrote a name: as written
           "p5": [("Ivy Chen; Jo Ki", "length"), ""]}     # names written and cut: as written, cut; an empty reply


def _load(**choose):
    def load(gensel, replies=REPLIES, people=PEOPLE):
        gensel.choose("c", gensel.group("g", people), "names", replies, options=3, lists=people, **choose)
        return gen_select_names.load(SPEC, "qwen3-32b")
    return load


def test_the_answer_of_an_order_is_the_names_behind_the_numbers(gensel):
    got = _load()(gensel)
    assert got["answers"]["p1"] == [Answer("Ann Lee; Bo Park"), Answer("Zed Nobody; Ann Lee")]
    assert got["answers"]["p2"] == [Answer(""), Answer("Eve Stone")]
    assert got["answers"]["p3"] == [Answer("Flo Ward; Gus Hill"), Answer("Gus Hill; Ned Stray")]       # complete answers: finish stop
    assert got["answers"]["p4"] == [Answer("Hal Young", "stop")] and got["orders"]["p4"] == 1
    assert got["answers"]["p5"] == [Answer("Ivy Chen; Jo Ki", "length"), Answer("", "stop")]           # other text keeps its finish reason
    assert got["answers"]["p6"] == [Answer("")] and got["orders"]["p6"] == 0                           # not asked: no names
    assert got["orders"] == {"p1": 2, "p2": 2, "p3": 2, "p4": 1, "p5": 2, "p6": 0} and got["read_ids"] == IDS
    assert all(not a.read for answers in got["answers"].values() for a in answers)
    s = got["settings"]
    assert s["replies"] == {"replies": 9, "none": 1, "number_lists": 5, "other_text": 3, "answer_prefix": 1, "out_of_range": 1,
                            "repeated": 1, "cut": 3, "cut_last_number_dropped": 1} and list(s["replies"]) == list(COUNTS)
    assert (s["question"], s["options"], s["rule"], s["papers_asked"], s["papers_not_asked"]) == ("names", 3, "answer_count", 5, 1)
    assert got["kind"] == "gen_select_names" and got["upstream_runs"] == ["choose/c", "group/g"] and got["readers"] == {}
    assert got["answer_runs"] is None and got["partial"] is None and got["folder"] == "starts_choice"


def test_one_row_into_its_answer():
    """Number x is the option at place x of the row's ``shown``; an option's names are joined by "; "."""
    names = {7: ["Ann Lee"], 4: ["Bo Park"], 9: ["Cy Diaz"]}
    row = {"shown": [4, 9, 7], "generated_text": "3, 1", "finish_reason": "stop"}
    assert gen_select_names.reply_answer(row, read_numbers("3, 1", "stop", 3), names) == Answer("Ann Lee; Bo Park")
    assert gen_select_names.reply_answer(row, read_numbers("none", "stop", 3), names) == Answer("")
    assert gen_select_names.reply_answer(row, read_numbers("5", "stop", 3), names) == Answer("")            # no number of the question
    other = {**row, "generated_text": "34: none", "finish_reason": "length"}
    assert gen_select_names.reply_answer(other, read_numbers("34: none", "length", 3), names) == Answer("34: none", "length")


def test_a_run_that_does_not_fit_is_refused(gensel):
    """A lists run read as the names question, a duplicate order, and a paper with a name to show and no row."""
    group = gensel.group("g", PEOPLE)
    gensel.choose("l", group, "lists", {pid: ["1", "2"] for pid in ("p1", "p2", "p3", "p5")}, lists=PEOPLE)
    with pytest.raises(UpstreamError, match="asks the question 'lists', the names question is read here"):
        gen_select_names.load({**SPEC, "choose_run": "choose/l"}, "qwen3-32b")
    gensel.choose("twice", group, "names", REPLIES, options=3, lists=PEOPLE, rows=lambda rows: [*rows, rows[-1]])
    with pytest.raises(UpstreamError, match="paper p5 has the orders \\[0, 1, 1\\]"):
        gen_select_names.load({**SPEC, "choose_run": "choose/twice"}, "qwen3-32b")
    gensel.choose("c", group, "names", {k: v for k, v in REPLIES.items() if k != "p4"}, options=3, lists=PEOPLE)
    with pytest.raises(UpstreamError, match="paper p4 has 1 options in group/g \\(a question is asked from 1\\) and no row in choose/c"):
        gen_select_names.load(SPEC, "qwen3-32b")


def test_the_names_question_is_scored_against_the_stored_greedy_answer(gensel, make_exp):
    """The six papers by hand. p1: the method names Ann Lee and Bo Park, then Zed Nobody and Ann Lee: M 1.5, H 0.5
    (greedy: M 1, H 1). p2: "none" (no names, H 0), then Eve Stone: half a paper gained. p3: the cut list keeps two
    true authors, the other order one true and one made-up name. p4: the name the model wrote out is its true author
    (greedy: a refusal): gained. p5: the cut text loses its unfinished last name, the empty reply has no names (greedy
    named both): half a paper lost. p6: not asked, no names."""
    _load()(gensel)
    got = pipeline.compute(pipeline.load_score_experiment(make_exp(source={"kind": "gen_select_names", **SPEC})))
    rows = {r["paper_id"]: r for r in got["rows"]}
    assert (rows["p1"]["method_m"], rows["p1"]["method_h"], rows["p1"]["baseline_m"], rows["p1"]["baseline_h"]) == (1.5, 0.5, 1, 1)
    assert (rows["p2"]["method_m"], rows["p2"]["method_h"], rows["p2"]["method_no_names"], rows["p2"]["gained"]) == (0.5, 0, 0.5, 0.5)
    assert (rows["p3"]["method_m"], rows["p3"]["method_h"], rows["p3"]["method_perfect"], rows["p3"]["baseline_perfect"]) == (1.5, 0.5, 0.5, 1)
    assert (rows["p4"]["method_m"], rows["p4"]["orders"], rows["p4"]["method_answers"], rows["p4"]["gained"]) == (1, 1, 1, 1)
    assert (rows["p5"]["method_m"], rows["p5"]["method_names"], rows["p5"]["lost"]) == (0.5, 0.5, 0.5)
    assert (rows["p6"]["method_m"], rows["p6"]["method_no_names"], rows["p6"]["orders"], rows["p6"]["method_answers"]) == (0, 1, 0, 1)
    total = got["bins"][-1]
    assert (total["papers"], total["method_answers"], total["method_answers_no_names"], total["method_read"]) == (6, 10, 3, 0)
    assert total["gained"] == 1.5 and total["lost"] == 0.5 and total["method_m"] == pytest.approx(5 / 6)
    assert got["settings"]["source_runs"]["replies"]["other_text"] == 3 and got["readers"] == {}
