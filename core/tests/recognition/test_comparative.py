"""recognition/comparative.py, scheme B (design 6.1, 6.2, 10): the preflight of the shown texts, the per-window reply
budget, the reply parser and the vote scores. The parser keeps exact spellings only: the outer whitespace of the reply
and of each field is the only thing removed; case, periods, accents, commas and inner spaces are never repaired.
Papers (multi) split on ";" only; PopQA (single) reads the whole reply as one field. The greedy window generation on the
tiny model is tested in test_comparative_generation.py."""

import pytest

from shared_core.llm.batching import token_ids
from shared_core.recognition.comparative import ROW_COLUMNS, budget, check_shown, parse_reply, vote_scores
from shared_core.recognition.grouping import schedule, windows
from shared_core.recognition.schema import VOTING_STATUSES, WINDOW_STATUSES

NO = "NO_MATCH"
NAMES = ["Bob Kay", "Ann Lee", "C. Dee", "A. Lee"]        # "Ann Lee" and "A. Lee" stay two candidates


def parse(text, shown=NAMES, fmt="multi", finish="stop"):
    return parse_reply(text, finish, shown, fmt, NO)


# --- parse_reply: statuses ---------------------------------------------------------------------------------------

def test_valid_multi_reply_picks_positions_in_reply_order():
    assert parse("Ann Lee; Bob Kay") == {"status": "valid", "picked": [1, 0], "unmatched": [], "repeats": []}
    assert parse("C. Dee; Ann Lee")["picked"] == [2, 1]
    assert parse("Ann Lee;Bob Kay")["picked"] == [1, 0]                   # spaces around fields are stripped
    assert parse("\n  Ann Lee ;  Bob Kay \n")["picked"] == [1, 0]         # outer whitespace too
    assert parse("Ann Lee; Bob Kay; C. Dee; A. Lee")["picked"] == [1, 0, 2, 3]


def test_initial_and_full_name_are_different_fields():
    assert parse("A. Lee")["picked"] == [3]
    assert parse("Ann Lee")["picked"] == [1]
    got = parse("A Lee")                                                   # no period: no match, no repair
    assert got["status"] == "invalid" and got["picked"] == [] and got["unmatched"] == ["A Lee"]


@pytest.mark.parametrize("reply", ["ann lee", "Ann Lee.", "Ann  Lee", "Ann Lee,", "Lee, Ann", "Bob Kay and Ann Lee",
                                   "1. Ann Lee", "Ann Lee, Bob Kay"])
def test_no_repair_of_case_punctuation_or_spaces(reply):
    got = parse(reply)
    assert got["status"] == "invalid" and got["picked"] == [] and got["unmatched"] == [reply]


def test_accents_are_not_repaired():
    shown = ["José Ruiz", "Ann Lee"]
    assert parse("José Ruiz", shown)["picked"] == [0]
    assert parse("Jose Ruiz", shown)["status"] == "invalid"


def test_partial_reply_keeps_exact_fields_and_logs_the_rest():
    got = parse("Ann Lee; Zed Quo; A Lee")
    assert got == {"status": "partial", "picked": [1], "unmatched": ["Zed Quo", "A Lee"], "repeats": []}


def test_empty_field_from_a_trailing_semicolon_is_unmatched():
    got = parse("Ann Lee; ")                         # outer strip -> "Ann Lee;" -> fields "Ann Lee" and ""
    assert got == {"status": "partial", "picked": [1], "unmatched": [""], "repeats": []}


def test_repeated_fields_vote_once_and_are_logged():
    got = parse("Ann Lee; Ann Lee; Bob Kay; Ann Lee")
    assert got == {"status": "valid", "picked": [1, 0], "unmatched": [], "repeats": ["Ann Lee", "Ann Lee"]}


def test_abstain_is_the_reserved_reply_alone():
    for reply in (NO, "  NO_MATCH\n"):
        assert parse(reply) == {"status": "abstain", "picked": [], "unmatched": [], "repeats": []}
        assert parse(reply, ["Paris"], "single") == {"status": "abstain", "picked": [], "unmatched": [], "repeats": []}
    assert parse("no_match")["status"] == "invalid"                     # the marker is exact too
    assert parse("NO_MATCH.")["status"] == "invalid"


def test_reserved_reply_beside_names_is_mixed_and_does_not_vote():
    got = parse("Ann Lee; NO_MATCH")
    assert got["status"] == "mixed" and got["picked"] == [1]           # recorded, never voted (vote_scores)
    assert parse("NO_MATCH;Bob Kay")["status"] == "mixed"
    assert parse("NO_MATCH; Zed")["status"] == "mixed"
    assert "mixed" not in VOTING_STATUSES


def test_empty_reply_differs_from_an_abstention():
    for reply in ("", "   ", "\n"):
        assert parse(reply) == {"status": "empty", "picked": [], "unmatched": [], "repeats": []}
        assert parse(reply, ["Paris"], "single")["status"] == "empty"


def test_truncation_wins_over_any_content():
    for reply in ("Ann Lee; Bob", "Ann Lee", NO, ""):
        got = parse(reply, finish="length")
        assert got["status"] == "truncated" and got["picked"] == []


def test_literal_none_is_an_option_not_an_abstention():
    shown = ["None", "Paris"]
    assert parse("None", shown, "single")["picked"] == [0]
    assert parse("None", shown)["picked"] == [0]
    assert parse("None", ["Paris"], "single")["status"] == "invalid"     # not the marker, not shown
    assert parse("none", shown, "single")["status"] == "invalid"


def test_single_reply_is_one_field_commas_and_semicolons_included():
    shown = ["Paris, France", "Paris", "Rock; Pop"]
    assert parse("Paris, France", shown, "single") == {"status": "valid", "picked": [0], "unmatched": [],
                                                        "repeats": []}
    assert parse("Rock; Pop", shown, "single")["picked"] == [2]
    got = parse("Paris; Lyon", shown, "single")
    assert got == {"status": "invalid", "picked": [], "unmatched": ["Paris; Lyon"], "repeats": []}
    assert parse("Paris; NO_MATCH", shown, "single")["status"] == "invalid"  # one field, no exact match
    assert parse(" Paris\n", shown, "single")["picked"] == [1]


def test_multiword_answer_with_commas_in_single_format():
    shown = ["Washington, D.C.", "Washington", "D.C."]
    assert parse("Washington, D.C.", shown, "single")["picked"] == [0]
    assert parse("Washington, D.C", shown, "single")["status"] == "invalid"


def test_statuses_are_the_schema_statuses():
    replies = ["Ann Lee", "Ann Lee; Zed", NO, "", "Ann Lee; NO_MATCH", "Zed"]
    assert {parse(r)["status"] for r in replies} | {parse("x", finish="length")["status"]} == set(WINDOW_STATUSES)


def test_parse_refuses_unknown_format_or_finish_reason():
    with pytest.raises(ValueError):
        parse("Ann Lee", fmt="several")
    with pytest.raises(ValueError):
        parse("Ann Lee", finish="eos")


# --- check_shown -------------------------------------------------------------------------------------------------

def test_check_shown_accepts_ordinary_options():
    check_shown(NAMES, "multi", NO)
    check_shown(["None", "Paris, France", "Rock; Pop"], "single", NO)    # ";" is allowed in a one-field reply


@pytest.mark.parametrize("texts,fmt", [
    (["Ann Lee", NO], "multi"),                  # collides with the reserved reply
    (["Paris", NO], "single"),
    (["Ann Lee", "Ann Lee"], "multi"),           # duplicate display texts
    (["Paris", "Paris"], "single"),
    (["Lee; Ann"], "multi"),                     # a semicolon inside a paper name
    ([" Ann Lee"], "multi"),                     # outer whitespace could never be copied back exactly
    (["Paris\n"], "single"),
    ([""], "single"),                            # an empty text is the empty reply
])
def test_check_shown_refusals(texts, fmt):
    with pytest.raises(ValueError):
        check_shown(texts, fmt, NO)


def test_check_shown_refuses_unknown_format():
    with pytest.raises(ValueError):
        check_shown(NAMES, "several", NO)


# --- budget ------------------------------------------------------------------------------------------------------

def _n(tokenizer, text):
    return len(token_ids(tokenizer, text))


def test_budget_multi_is_the_whole_group_joined(tokenizer):
    shown = ["Bartholomew Kayleigh-Smythe", "Ann Lee", "C. Dee"]
    joined = _n(tokenizer, "; ".join(shown))
    assert joined > _n(tokenizer, NO)
    assert budget(tokenizer, shown, "multi", NO, 16) == joined + 16


def test_budget_single_is_the_longest_option_in_tokens(tokenizer):
    shown = ["aaaaaaaaaaaaaaaaaaaaaaaa", "Xq Zv Jk Pw Qz", "Paris"]
    longest_chars, longest_tokens = max(shown, key=len), max(shown, key=lambda t: _n(tokenizer, t))
    assert longest_chars != longest_tokens                               # the test tells tokens from characters
    want = max(_n(tokenizer, t) for t in shown + [NO]) + 16
    assert budget(tokenizer, shown, "single", NO, 16) == want


def test_budget_is_at_least_the_reserved_reply(tokenizer):
    assert _n(tokenizer, "A") < _n(tokenizer, NO)
    assert budget(tokenizer, ["A"], "multi", NO, 16) == _n(tokenizer, NO) + 16
    assert budget(tokenizer, ["A"], "single", NO, 0) == _n(tokenizer, NO)


def test_budget_refuses_an_empty_window_a_negative_margin_or_an_unknown_format(tokenizer):
    with pytest.raises(ValueError):
        budget(tokenizer, [], "multi", NO, 16)
    with pytest.raises(ValueError):
        budget(tokenizer, ["Ann Lee"], "multi", NO, -1)
    with pytest.raises(ValueError):
        budget(tokenizer, ["Ann Lee"], "several", NO, 16)


# --- vote_scores -------------------------------------------------------------------------------------------------

def _rows(wins, statuses, picks):
    return [{"window": i, "members": list(w), "status": s, "picked": p}
            for i, (w, s, p) in enumerate(zip(wins, statuses, picks))]


def test_vote_scores_on_the_design_example():
    """Windows (b, a, c), (c, b, a), (a, c, b) with a, b, c = places 0, 1, 2. Window 0 picks a and c (positions 1, 2),
    window 1 abstains, window 2 picks a and an unmatched field (partial). a: 2 votes of 3, b: 0, c: 1."""
    wins = windows((1, 2, 0), (0, 2, 1))
    rows = _rows(wins, ["valid", "abstain", "partial"], [[1, 2], [], [0]])
    got = vote_scores(rows, 3, 3)
    assert got == [{"place": 0, "votes": 2, "appearances": 3, "score": 2 / 3, "companions": 2},
                   {"place": 1, "votes": 0, "appearances": 3, "score": 0.0, "companions": 2},
                   {"place": 2, "votes": 1, "appearances": 3, "score": 1 / 3, "companions": 2}]


def test_invalid_and_abstaining_windows_stay_in_the_denominator():
    n, m = 10, 8
    wins = schedule(n, m, 42, "p", 8)
    statuses = ["valid"] + ["abstain", "invalid", "empty", "truncated", "mixed"] + ["abstain"] * 4
    picks = [[0]] + [[]] * 4 + [[0, 1]] + [[]] * 4                     # the mixed window's picks do not vote
    got = vote_scores(_rows(wins, statuses, picks), n, m)
    voted = wins[0][0]
    assert [r["votes"] for r in got] == [int(p == voted) for p in range(n)]
    assert [r["score"] for r in got] == [int(p == voted) / m for p in range(n)]
    assert all(r["appearances"] == m for r in got)


def test_companions_are_distinct_places_met():
    n, m = 30, 8
    wins = schedule(n, m, 42, "p30", 32)
    got = vote_scores(_rows(wins, ["abstain"] * n, [[]] * n), n, m)
    want = [len({q for w in wins if p in w for q in w} - {p}) for p in range(n)]
    assert [r["companions"] for r in got] == want and all(r["score"] == 0.0 for r in got)


def test_vote_scores_of_an_empty_pool():
    assert vote_scores([], 0, 0) == []


@pytest.mark.parametrize("change", ["missing", "duplicate", "unbalanced", "bad_position", "bad_status",
                                    "picked_twice"])
def test_vote_scores_refuse_an_incomplete_or_inconsistent_run(change):
    """A missing window is an incomplete run, never an abstention; nor is a window held twice."""
    wins = windows((1, 2, 0), (0, 2, 1))
    rows = _rows(wins, ["valid", "valid", "valid"], [[0], [1], [2]])
    if change == "missing":
        rows = rows[:2]
    elif change == "duplicate":
        rows = rows + [dict(rows[0])]
    elif change == "unbalanced":
        rows[0]["members"] = [1, 1, 2]
    elif change == "bad_position":
        rows[0]["picked"] = [3]
    elif change == "bad_status":
        rows[0]["status"] = "ok"
    elif change == "picked_twice":
        rows[0]["picked"] = [0, 0]
    with pytest.raises(ValueError):
        vote_scores(rows, 3, 3)


# --- the raw row -------------------------------------------------------------------------------------------------

def test_row_columns_hold_the_window_record():
    need = {"question_id", "window", "members", "shown", "prompt_sha256", "budget", "text", "token_ids",
            "token_logps", "finish_reason", "status", "picked", "unmatched", "repeats"}
    assert need <= set(ROW_COLUMNS) and all(isinstance(t, type) for t in ROW_COLUMNS.values())
