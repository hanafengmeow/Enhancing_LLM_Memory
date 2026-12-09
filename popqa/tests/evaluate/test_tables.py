"""tables.py: one question's scores in both channels, one rule for refusals on both sides, the groups (LongTailQA's
939 + 460), the summary over blocks, the counts and the positions of the chosen options."""

import math

from popqa.common.normal import normal_form
from popqa.evaluate.tables import blocks_of, counts, groups, positions, question_row, summary

Q = {"qid": "popqa:1", "source": "popqa", "relation": "occupation", "s_pop": 50, "subject_key": "Q1",
     "question": "What is X's occupation?", "answers": ["politician", "political leader"]}


def opts(*texts):
    return [{"option": i, "text": t, "normal": normal_form(t), "candidates": [i]} for i, t in enumerate(texts)]


def opts_c(*pairs):
    """Options with their candidates: ``(text, [candidate ids])``."""
    return [{**o, "candidates": c} for o, (_, c) in zip(opts(*(t for t, _ in pairs)), pairs)]


def cands(*scores):
    """Candidates with ``(text, forward_sum, forward_mean)``."""
    return [{"candidate": i, "text": t, "forward_sum": s, "forward_mean": m} for i, (t, s, m) in enumerate(scores)]


def choice(order, text, shown=(0, 1)):
    return {"order": order, "text": text, "shown": list(shown)}


def test_a_question_s_scores_in_both_channels():
    """Greedy wrote a sentence holding the gold; the method chose politician in 3 orders and abstained in 1."""
    choices = [choice(k, t) for k, t in enumerate(["politician", "politician", "none", "Politician."])]
    r = question_row(Q, "X was a politician from Ohio.", ["politician"], True, opts("politician", "lawyer"), choices,
                     cands(("politician", -1.0, -0.5), ("lawyer", -2.0, -1.0)))
    assert (r["greedy_main_text"], r["greedy_strict_text"], r["greedy_strict_answer"]) == (1.0, 1.0, 1.0)
    assert r["method_strict_answer"] == 0.75 and r["method_strict_text"] == 0.75 and r["method_main_text"] == 0.75
    assert r["method_how"] == ["exact", "exact", "abstain", "exact"] and r["method_position"] == [0, 0, None, 0]
    assert r["method_option"] == [0, 0, None, 0] and r["method_order"] == [0, 1, 2, 3]


def test_a_refusal_is_scored_by_the_same_rule_on_both_sides():
    """Code review P2-3: a refusal holding a gold string by chance ("IN" in "information") scores the same for the
    direct answer and for the method when both write it."""
    q = {**Q, "answers": ["IN", "India"]}
    refusal = "I do not have information about this person."
    r = question_row(q, refusal, [], True, opts("India", "Pakistan"), [choice(0, refusal), choice(1, refusal)],
                     cands(("India", -1.0, -1.0), ("Pakistan", -2.0, -2.0)))
    assert r["greedy_main_text"] == r["method_main_text"] == 1.0
    assert r["greedy_strict_text"] == r["method_strict_text"] == 0.0 and r["greedy_refusal"] is True


def test_a_direct_answer_naming_several_counts_on_main_when_any_holds_a_gold():
    """The user, 2026-12-09: one score as the prior work's, which scores the whole reply: "singer and music manager",
    split by the judge into two answers, counts on main when the second holds a gold; strict reads the first only
    (designdoc Open 7). 54 of 19,865 questions are such a case."""
    q = {**Q, "answers": ["music manager", "talent manager"]}
    r = question_row(q, "singer and music manager", ["singer", "music manager"], True, opts("music manager", "singer"),
                     [choice(0, "music manager"), choice(1, "singer")],
                     cands(("singer", -1.0, -1.0), ("music manager", -2.0, -1.0)))
    assert r["greedy_main_answer"] == 1.0 and r["greedy_strict_answer"] == 0.0 and r["greedy_main_text"] == 1.0
    assert r["greedy_answer"] == "singer" and r["greedy_answers"] == ["singer", "music manager"]
    assert r["method_main_answer"] == 0.5


def test_an_unsure_greedy_reply_has_no_answer_channel_and_no_options_score_zero():
    r = question_row(Q, "Hmm, X might be a politician or a lawyer.", [], False, [], [], cands(("Hmm", -1.0, -1.0)))
    assert r["greedy_strict_answer"] is None and r["method_strict_answer"] == 0.0 and r["method_how"] == ["no_options"]
    assert r["greedy_is_candidate0"] is False
    assert r["fwd_sum_option"] is None and r["fwd_sum_strict_answer"] == 0.0 and r["fwd_mean_main_answer"] == 0.0


def test_the_forward_selectors_pick_by_whole_and_per_token_score():
    """The selector's worked example: "lawyer" alone has the best whole score; "politician" is held by a longer
    candidate with the better per-token score. The written choice does not matter to them."""
    c = cands(("lawyer", -0.5, -0.25), ("He is a politician", -1.2, -0.2), ("politician", -2.0, -1.0))
    r = question_row(Q, "lawyer", ["lawyer"], True, opts_c(("politician", [1, 2]), ("lawyer", [0])),
                     [choice(0, "none"), choice(1, "none")], c)
    assert (r["fwd_sum_option"], r["fwd_sum_text"], r["fwd_sum_main_answer"]) == (1, "lawyer", 0.0)
    assert (r["fwd_mean_option"], r["fwd_mean_text"], r["fwd_mean_strict_answer"]) == (0, "politician", 1.0)
    assert r["greedy_is_candidate0"] is True and r["method_main_answer"] == 0.0


def test_longtailqa_s_set_is_the_unrewritten_originals_plus_the_rewritten_questions():
    g = groups({"2"})
    rows = [{"qid": "popqa:1", "source": "popqa", "s_pop": 50}, {"qid": "popqa:2", "source": "popqa", "s_pop": 50},
            {"qid": "popqa-disamb:2", "source": "popqa-disamb", "s_pop": 50}, {"qid": "popqa:3", "source": "popqa", "s_pop": 500}]
    assert [r["qid"] for r in rows if g["longtailqa (939 + 460)"](r)] == ["popqa:1", "popqa-disamb:2"]
    assert [r["qid"] for r in rows if g["popqa s_pop<100"](r)] == ["popqa:1", "popqa:2"]


def test_blocks_join_a_shared_subject_or_text():
    rows = [{"subject_key": "Q1", "question": "a"}, {"subject_key": "Q2", "question": "a"}, {"subject_key": "Q2", "question": "b"},
            {"subject_key": "Q3", "question": "c"}]
    b = blocks_of(rows)
    assert b[0] == b[1] == b[2] != b[3]


def make_rows():
    return [question_row({**Q, "qid": f"popqa:{i}", "subject_key": f"Q{i}"}, "lawyer", ["lawyer"], i != 2,
                         opts_c(("politician", [1]), ("lawyer", [0])),
                         [choice(0, "politician", (0, 1)), choice(1, "lawyer", (0, 1))],
                         cands(("lawyer", -0.1, -0.1), ("politician", -3.0, -1.5)))
            for i in range(4)]


def test_the_summary_pairs_only_questions_scored_on_both_sides():
    s = {(r["group"], r["side"], r["metric"]): r for r in summary(make_rows(), 200, 1, 0.95, set())}
    assert s[("popqa", "method", "strict_answer")]["n"] == 3 and s[("popqa", "method", "strict_text")]["n"] == 4
    assert s[("popqa", "method", "strict_text")]["diff"] == 0.5 and s[("popqa", "method", "strict_text")]["greedy"] == 0.0
    assert s[("popqa s_pop<100", "method", "strict_text")]["n"] == 4 and math.isnan(s[("witqa", "method", "main_text")]["diff"])


def test_the_summary_compares_each_selector_with_greedy_in_the_answer_channel_only():
    s = {(r["group"], r["side"], r["metric"]): r for r in summary(make_rows(), 200, 1, 0.95, set())}
    assert {k[1:] for k in s if k[0] == "popqa" and k[1] != "method"} == {
        (p, m) for p in ("fwd_sum", "fwd_mean") for m in ("main_answer", "strict_answer")}
    assert s[("popqa", "fwd_sum", "strict_answer")]["side_mean"] == 0.0     # picks lawyer, gold politician
    assert s[("popqa", "fwd_sum", "strict_answer")]["n"] == 3


def test_counts_and_positions():
    c = {r["group"]: r for r in counts(make_rows(), set())}["popqa"]
    assert c["questions"] == 4 and c["method_exact"] == 1.0 and c["greedy_unsure"] == 0.25
    assert c["greedy_differs_from_candidate0"] == 0.0 and c["greedy_refusal"] == 0.0
    pos = positions(make_rows())                       # the 4 rows share one question text: counted once
    assert pos == [{"n_shown": 2, "position": 0, "choices": 1, "share": 0.5}, {"n_shown": 2, "position": 1, "choices": 1, "share": 0.5}]
    other = [{**r, "question": f"q{i}"} for i, r in enumerate(make_rows())]
    assert positions(other)[0]["choices"] == 4
