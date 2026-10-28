"""grouping.py, the design's worked example: spellings of one person merge (surname + first initial), two names with
one key in one answer stay two people, an answer without names gives no list, a tie of spellings shows the earliest,
and the numbers the ranking rules read."""

import pytest

from gen_select.group.grouping import group_paper


def _row(i, text, logp=None):
    return {"sample_index": i, "text": text, "finish_reason": "stop", "token_logp": logp, "end_logp": None}


ROWS = [_row(0, "Gary T. Horowitz; Veronika E. Hubeny", [-1.0, -3.0]), _row(1, "G. Horowitz; V. Hubeny", [-2.0]),
        _row(2, "Gabor Kunstatter; James Louko", [-4.0]), _row(3, "I could not find a paper with this title.", [-1.0]),
        _row(4, "Xiaoyan Zhang; Xinyi Zhang", [-5.0, -7.0])]


def test_the_worked_example():
    g = group_paper(ROWS, 5)
    assert g["no_name_samples"] == [3]
    by_people = {tuple(lst["people"]): lst for lst in g["lists"]}
    hh = by_people[("horowitz_g", "hubeny_v")]
    assert hh["samples"] == [0, 1] and hh["n_answers"] == 2 and hh["first_sample"] == 0
    assert hh["shown_text"] == "Gary T. Horowitz; Veronika E. Hubeny"           # 1 to 1: the earliest
    assert hh["name_frequency"] == pytest.approx(0.4) and hh["mean_logp"] == pytest.approx((-2.0 + -2.0) / 2)
    assert by_people[("zhang_x", "zhang_x")]["name_frequency"] == pytest.approx(0.2)   # two people, one key
    assert by_people[("kunstatter_g", "louko_j")]["name_frequency"] == pytest.approx(0.2)
    spell = {p["key"]: p["spellings"] for p in g["people"]}
    assert spell["horowitz_g"] == {"Gary T. Horowitz": [0], "G. Horowitz": [1]}


def test_only_the_first_k_answers_count_and_a_missing_log_p_gives_none():
    g = group_paper([{**r, "token_logp": None} for r in ROWS], 2)
    assert [lst["samples"] for lst in g["lists"]] == [[0, 1]] and g["lists"][0]["mean_logp"] is None


def test_the_order_of_the_names_does_not_make_another_list():
    g = group_paper([_row(0, "G. Horowitz; V. Hubeny"), _row(1, "V. Hubeny; G. Horowitz")], 2)
    assert [lst["samples"] for lst in g["lists"]] == [[0, 1]]


def test_mean_logp_is_the_mean_of_each_answers_mean_end_token_included():
    rows = [{**_row(0, "A. One", [-1.0, -1.0, -1.0]), "end_logp": -1.0},       # answer mean -1
            {**_row(1, "A. One", [-4.0]), "end_logp": -2.0}]                    # answer mean -3
    assert group_paper(rows, 2)["lists"][0]["mean_logp"] == pytest.approx(-2.0)   # pooled tokens would give -10/6
