"""tables.py: one question's scores in both channels and the summary over blocks, on a hand-made example."""

import math

from popqa.common.normal import normal_form
from popqa.evaluate.tables import blocks_of, question_row, summary

Q = {"qid": "popqa:1", "source": "popqa", "relation": "occupation", "s_pop": 50, "subject_key": "Q1",
     "question": "What is X's occupation?", "answers": ["politician", "political leader"]}


def opts(*texts):
    return [{"option": i, "text": t, "normal": normal_form(t)} for i, t in enumerate(texts)]


def test_a_question_s_scores_in_both_channels():
    """Greedy wrote a sentence holding the gold; the method chose politician in 3 orders and abstained in 1."""
    choices = [{"order": k, "text": t} for k, t in enumerate(["politician", "politician", "none", "Politician."])]
    r = question_row(Q, "X was a politician from Ohio.", "politician", True, opts("politician", "lawyer"), choices)
    assert (r["greedy_main_text"], r["greedy_strict_text"], r["greedy_strict_answer"]) == (1.0, 1.0, 1.0)
    assert r["method_strict_answer"] == 0.75 and r["method_strict_text"] == 0.75 and r["method_main_text"] == 0.75
    assert r["method_how"] == ["exact", "exact", "abstain", "exact"]


def test_an_unsure_greedy_reply_has_no_answer_channel_and_no_options_score_zero():
    r = question_row(Q, "Hmm, X might be a politician or a lawyer.", None, False, [], [])
    assert r["greedy_strict_answer"] is None and r["method_strict_answer"] == 0.0 and r["method_how"] == ["no_options"]


def test_blocks_join_a_shared_subject_or_text():
    rows = [{"subject_key": "Q1", "question": "a"}, {"subject_key": "Q2", "question": "a"}, {"subject_key": "Q2", "question": "b"},
            {"subject_key": "Q3", "question": "c"}]
    b = blocks_of(rows)
    assert b[0] == b[1] == b[2] != b[3]


def test_the_summary_pairs_only_questions_scored_on_both_sides():
    rows = [question_row({**Q, "qid": f"popqa:{i}", "subject_key": f"Q{i}"}, "lawyer", "lawyer", i != 2,
                         opts("politician", "lawyer"), [{"order": 0, "text": "politician"}, {"order": 1, "text": "lawyer"}])
            for i in range(4)]
    s = {(r["group"], r["metric"]): r for r in summary(rows, 200, 1, 0.95)}
    assert s[("popqa", "strict_answer")]["n"] == 3 and s[("popqa", "strict_text")]["n"] == 4
    assert s[("popqa", "strict_text")]["diff"] == 0.5 and s[("popqa", "strict_text")]["greedy"] == 0.0
    assert s[("popqa s_pop<100", "strict_text")]["n"] == 4 and math.isnan(s[("witqa", "main_text")]["diff"])
