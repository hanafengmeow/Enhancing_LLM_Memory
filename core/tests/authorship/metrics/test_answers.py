"""answers.py (shared_core.authorship.metrics.answers): the final-answer reading rules moved into the core from
analysis.common.replies (without_answer_prefix, is_none), starts_choice.evaluate.results (names_once) and
analysis.score.answers (read_names, score_answer, METRICS, NO_VALUE) without any change of behaviour, and the two
helpers of the recognition design (section 7.4): matched_gold_indices (the true-author rows behind M) and transitions
(retained, recovered, lost).

PARITY holds the outputs of the analysis functions as they were before the move (computed with them on 2026-12-16 and
written here as literals: the core may not import analysis), so the move is checked against the old behaviour even
after the old modules import the core's functions back."""

import random

import pytest

from shared_core.authorship.metrics.answers import (METRICS, NO_VALUE, is_none, matched_gold_indices, names_once,
                                                    read_names, score_answer, transitions, without_answer_prefix)

GOLD = ["Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun"]
TWICE = ["Wei Wang", "Bo Li", "Wei Wang", "W. Wang"]           # a true list with the same string twice


# ── the worked examples of the docstrings ────────────────────────────────────

@pytest.mark.parametrize("text, body", [("Answer: A; B", "A; B"), ("  answer :none \n", "none"), ("ANSWER:Ann Lee", "Ann Lee"),
                                        ("Ann Lee; Answer: Bo Park", "Ann Lee; Answer: Bo Park"),
                                        ("Answer: Answer: Ann Lee", "Answer: Ann Lee"), (None, ""), ("  ", "")])
def test_a_leading_answer_is_removed_once(text, body):
    assert without_answer_prefix(text) == body


@pytest.mark.parametrize("text", ["none", "None", "NONE.", " none \n", "Answer: none", '"none"', "'None'.", "“none”"])
def test_the_reply_none(text):
    assert is_none(text)


@pytest.mark.parametrize("text", ["", None, "None of the above", "A; none", "none; Ann Lee", "nonexistent", "Nona Lee", "no"])
def test_other_text_is_not_the_reply_none(text):
    assert not is_none(text)


def test_a_name_is_kept_once_at_its_first_place():
    """One line, single spaces, no final full stop: the same name; two spellings of one person stay two names."""
    assert names_once(["Ann Lee", "Bo  Park", "Ann Lee.", "A. Lee", "Bo Park"]) == ["Ann Lee", "Bo Park", "A. Lee"]
    assert names_once([]) == []


def test_read_names_worked_examples():
    assert read_names("Answer: Ann Lee; Bo Park; Ann Lee", "stop") == ["Ann Lee", "Bo Park"]
    assert read_names("none", "stop") == []
    assert read_names("Ann Lee; Bo Park; Cy Di", "length") == ["Ann Lee", "Bo Park"]      # the unfinished last name dropped
    assert read_names("Ann Lee; Bo Park;", "length") == ["Ann Lee", "Bo Park"]             # cut after a separator: kept
    assert read_names("Ann Lee; Bo Park; none", "stop") == ["Ann Lee", "Bo Park"]          # an item "none" is no name


def test_score_answer_worked_example():
    """4 true authors; the answer names 1 of them and 2 made-up names."""
    got = score_answer(GOLD, "Wei Liu; Xiangyu Zhang; Li Wang", "stop")
    assert list(got) == list(METRICS)
    assert (got["m"], got["h"], got["u"], got["names"], got["m_strict"]) == (1, 2, 3, 3, 1)
    assert got["coverage"] == 1 / 4 and got["recall"] == 1 / 6 and got["precision"] == 1 / 3 and got["f1"] == 2 / 7
    assert (got["perfect"], got["any"], got["first_author"], got["no_names"]) == (0, 1, 0, 0)
    assert score_answer(GOLD, "none", "stop")["precision"] is NO_VALUE and NO_VALUE is None
    with pytest.raises(ValueError, match="no true author"):
        score_answer([], "Kaiming He", "stop")


# ── parity with the analysis functions before the move ───────────────────────

# (true authors, reply, finish reason, read_names, score_answer's values in METRICS order, matched_gold_indices).
# Every row but the last column was computed by analysis.score.answers on 2026-12-16 (before the move); the last
# column by the vendor matcher's gt_index on the same strong pairs (its length is M in every row).
PARITY = [
    (GOLD, "Kaiming He; Xiangyu Zhang; Shaoqing Ren; Jian Sun", "stop", ["Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun"], (4, 0, 0, 4, 4, 1.0, 1.0, 1.0, 1.0, 1, 1, 1, 0), [0, 1, 2, 3]),
    (GOLD, "Answer: Kaiming He; Wei Liu; Kaiming He", "stop", ["Kaiming He", "Wei Liu"], (1, 1, 3, 2, 1, 0.25, 0.2, 0.5, 0.3333333333333333, 0, 1, 1, 0), [0]),
    (GOLD, "The authors are: K. He; X. Zhang; Li Wang", "stop", ["K. He", "X. Zhang", "Li Wang"], (2, 1, 2, 3, 0, 0.5, 0.4, 0.6666666666666666, 0.5714285714285714, 0, 1, 1, 0), [0, 1]),
    (GOLD, "The paper was written by Kaiming He and Jian Sun", "stop", ["Kaiming He", "Jian Sun"], (2, 0, 2, 2, 2, 0.5, 0.5, 1.0, 0.6666666666666666, 0, 1, 1, 0), [0, 3]),
    (GOLD, "Kaiming He, Xiangyu Zhang, Jian Sun", "stop", ["Kaiming He", "Xiangyu Zhang", "Jian Sun"], (3, 0, 1, 3, 3, 0.75, 0.75, 1.0, 0.8571428571428571, 0, 1, 1, 0), [0, 1, 3]),
    (GOLD, "1. Kaiming He\n2. Jian Sun\n3. Wei Liu", "stop", ["Kaiming He", "Jian Sun", "Wei Liu"], (2, 1, 2, 3, 2, 0.5, 0.4, 0.6666666666666666, 0.5714285714285714, 0, 1, 1, 0), [0, 3]),
    (GOLD, "<think>\n</think>\n\nKaiming He; Jian Sun", "stop", ["Kaiming He", "Jian Sun"], (2, 0, 2, 2, 2, 0.5, 0.5, 1.0, 0.6666666666666666, 0, 1, 1, 0), [0, 3]),
    (GOLD, "Kaiming He; Jian Sun; Shaoq", "length", ["Kaiming He", "Jian Sun"], (2, 0, 2, 2, 2, 0.5, 0.5, 1.0, 0.6666666666666666, 0, 1, 1, 0), [0, 3]),
    (GOLD, "Kaiming He; Jian Sun;", "length", ["Kaiming He", "Jian Sun"], (2, 0, 2, 2, 2, 0.5, 0.5, 1.0, 0.6666666666666666, 0, 1, 1, 0), [0, 3]),
    (GOLD, "Kaiming He", "length", [], (0, 0, 4, 0, 0, 0.0, 0.0, None, 0.0, 0, 0, 0, 1), []),
    (GOLD, "He; Sun; Zhang", "stop", ["He", "Sun", "Zhang"], (0, 3, 4, 3, 0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0), []),
    (GOLD, "He Kaiming; Sun Jian", "stop", ["He Kaiming", "Sun Jian"], (2, 0, 2, 2, 0, 0.5, 0.5, 1.0, 0.6666666666666666, 0, 1, 1, 0), [0, 3]),
    (GOLD, "He K.; Sun J.", "stop", ["He K", "Sun J"], (2, 0, 2, 2, 0, 0.5, 0.5, 1.0, 0.6666666666666666, 0, 1, 1, 0), [0, 3]),
    (GOLD, "Kaiming He et al.", "stop", ["Kaiming He"], (1, 0, 3, 1, 1, 0.25, 0.25, 1.0, 0.4, 0, 1, 1, 0), [0]),
    (GOLD, "Kaiming He; none", "stop", ["Kaiming He"], (1, 0, 3, 1, 1, 0.25, 0.25, 1.0, 0.4, 0, 1, 1, 0), [0]),
    (GOLD, "none", "stop", [], (0, 0, 4, 0, 0, 0.0, 0.0, None, 0.0, 0, 0, 0, 1), []),
    (GOLD, "'None'.", "stop", [], (0, 0, 4, 0, 0, 0.0, 0.0, None, 0.0, 0, 0, 0, 1), []),
    (GOLD, "None of the above", "stop", ["None of the above"], (0, 1, 4, 1, 0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0), []),
    (GOLD, "I cannot provide the authors of this paper.", "stop", [], (0, 0, 4, 0, 0, 0.0, 0.0, None, 0.0, 0, 0, 0, 1), []),
    (GOLD, "", "stop", [], (0, 0, 4, 0, 0, 0.0, 0.0, None, 0.0, 0, 0, 0, 1), []),
    (GOLD, None, None, [], (0, 0, 4, 0, 0, 0.0, 0.0, None, 0.0, 0, 0, 0, 1), []),
    (GOLD, "Kaiming He; Wei  Liu.; Wei Liu; K. He", "stop", ["Kaiming He", "Wei Liu", "K. He"], (1, 2, 3, 3, 1, 0.25, 0.16666666666666666, 0.3333333333333333, 0.2857142857142857, 0, 1, 1, 0), [0]),
    (GOLD, '"Kaiming He; Jian Sun"', "stop", ["Kaiming He", "Jian Sun"], (2, 0, 2, 2, 2, 0.5, 0.5, 1.0, 0.6666666666666666, 0, 1, 1, 0), [0, 3]),
    (GOLD, "Kaiming He; Jian Sun\n\nThese are the authors I am sure of.", "stop", ["Kaiming He", "Jian Sun"], (2, 0, 2, 2, 2, 0.5, 0.5, 1.0, 0.6666666666666666, 0, 1, 1, 0), [0, 3]),
    (GOLD, "Daniel Král'; Kaiming He", None, ["Daniel Král'", "Kaiming He"], (1, 1, 3, 2, 1, 0.25, 0.2, 0.5, 0.3333333333333333, 0, 1, 1, 0), [0]),
    # the regression case of the design (7.3): a final apostrophe on the last name is removed by the reader
    (["Daniel Král", "Ann Lee"], "Ann Lee; Daniel Král'", "stop", ["Ann Lee", "Daniel Král"], (2, 0, 0, 2, 2, 1.0, 1.0, 1.0, 1.0, 1, 1, 1, 0), [0, 1]),
    (TWICE, "Wei Wang; Bo Li", "stop", ["Wei Wang", "Bo Li"], (2, 0, 2, 2, 2, 0.5, 0.5, 1.0, 0.6666666666666666, 0, 1, 1, 0), [0, 1]),
    (TWICE, "Wei Wang; W. Wang; Wei  Wang", "stop", ["Wei Wang", "W. Wang"], (2, 0, 2, 2, 1, 0.5, 0.5, 1.0, 0.6666666666666666, 0, 1, 1, 0), [0, 2]),
    (TWICE, "Wei Wang; Wang Wei; B. Li; Wang", "stop", ["Wei Wang", "Wang Wei", "B. Li", "Wang"], (3, 1, 1, 4, 1, 0.75, 0.6, 0.75, 0.75, 0, 1, 1, 0), [0, 1, 2]),
    (["Ann Lee", "Bo Park"], "Ann Lee; A. Lee", "stop", ["Ann Lee", "A. Lee"], (1, 1, 1, 2, 1, 0.5, 0.3333333333333333, 0.5, 0.5, 0, 1, 1, 0), [0]),
    (["A. Lee", "Ann Lee"], "Ann Lee", "stop", ["Ann Lee"], (1, 0, 1, 1, 0, 0.5, 0.5, 1.0, 0.6666666666666666, 0, 1, 1, 0), [0]),
    (["Ann Lee", "Ann Lee"], "Ann Lee; Ann Lee", "stop", ["Ann Lee"], (1, 0, 1, 1, 1, 0.5, 0.5, 1.0, 0.6666666666666666, 0, 1, 1, 0), [0]),
    # weak L5 pairs: the surname alone is no match, and the matcher's pool consumption is kept as it is
    (["Ann Lee", "Bo Lee"], "Bo Lee", "stop", ["Bo Lee"], (0, 1, 2, 1, 0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0), []),
    (["Ann Lee", "Bo Lee"], "Cy Lee; Bo Lee", "stop", ["Cy Lee", "Bo Lee"], (1, 1, 1, 2, 1, 0.5, 0.3333333333333333, 0.5, 0.5, 0, 1, 0, 0), [1]),
]


@pytest.mark.parametrize("gold, text, finish, names, values, indices", PARITY)
def test_the_reading_and_the_scores_are_unchanged(gold, text, finish, names, values, indices):
    assert read_names(text, finish) == names
    assert tuple(score_answer(gold, text, finish).values()) == values


# ── matched_gold_indices: the true-author rows behind M ───────────────────────

@pytest.mark.parametrize("gold, text, finish, names, values, indices", PARITY)
def test_the_matched_rows_are_those_of_the_strong_pairs(gold, text, finish, names, values, indices):
    """In the matcher's pair order, each row once, as many as M. Equal strings at different rows stay apart (TWICE:
    "Wei Wang" at rows 0 and 2); the rows are the matcher's assignment, not a verified identity (["A. Lee", "Ann Lee"] answered
    "Ann Lee": row 0, the first true author that matches, takes the name)."""
    got = matched_gold_indices(gold, text, finish)
    assert got == indices and len(got) == values[0] == score_answer(gold, text, finish)["m"]


_FIRST = ["Ann", "Bo", "Cy", "Wei", "Li"]
_LAST = ["Lee", "Park", "Wang", "Li", "Sun"]


def _spelling(rng: random.Random, first: str, last: str) -> str:
    """One way a model may write a name: in full, initial + surname, surname alone (L5), surname first, or a
    different given name with the same surname (a made-up name)."""
    return rng.choice([f"{first} {last}", f"{first[0]}. {last}", last, f"{last} {first}", f"{rng.choice(_FIRST)} {last}"])


def _reply(rng: random.Random, gold: list[str]) -> tuple[str, str | None]:
    """(reply, finish reason) to a true list: its spellings and made-up names, sometimes with "Answer:", a final ";",
    a cut or "none"."""
    names = [_spelling(rng, *rng.choice(gold).split()) if rng.random() < 0.6 else f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
             for _ in range(rng.randint(0, 7))]
    text = "; ".join(names) + rng.choice(["", "", ";"])
    text = rng.choice(["", "", "Answer: "]) + (text if names or rng.random() < 0.5 else "none")
    return text, rng.choice(["stop", "length", None])


def _cases(n: int, seed: int):
    """(true authors, greedy reply, its finish reason, method reply, its finish reason): random true lists with
    repeated strings and shared surnames, two replies to each."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        gold = [f"{rng.choice(_FIRST)} {rng.choice(_LAST)}" for _ in range(rng.randint(1, 6))]
        out.append((gold, *_reply(rng, gold), *_reply(rng, gold)))
    return out


def test_the_matched_rows_are_as_many_as_m_on_many_answers():
    for gold, text, finish, _, _ in _cases(600, seed=7):
        got = matched_gold_indices(gold, text, finish)
        assert len(got) == score_answer(gold, text, finish)["m"], (gold, text, finish)
        assert got == sorted(set(got)) and all(0 <= i < len(gold) for i in got), (gold, text, finish)


# ── transitions: retained, recovered, lost ────────────────────────────────────

def test_transitions_worked_example():
    assert transitions([3, 0, 2], [2, 5, 3]) == {"retained": [2, 3], "recovered": [5], "lost": [0]}
    assert transitions([], []) == {"retained": [], "recovered": [], "lost": []}
    assert transitions([1], []) == {"retained": [], "recovered": [], "lost": [1]}
    assert transitions([], [1]) == {"retained": [], "recovered": [1], "lost": []}


def test_equal_true_names_at_different_rows_are_not_collapsed():
    """TWICE: the greedy answer names rows 0 and 1, the method rows 0 and 2; row 2 holds the same string as row 0 and is
    still a recovered author, row 1 a lost one."""
    greedy = matched_gold_indices(TWICE, "Wei Wang; Bo Li", "stop")
    method = matched_gold_indices(TWICE, "Wei Wang; W. Wang", "stop")
    assert (greedy, method) == ([0, 1], [0, 2])
    assert transitions(greedy, method) == {"retained": [0], "recovered": [2], "lost": [1]}


def test_the_three_identities_hold_on_every_pair_of_answers():
    """retained + lost = greedy M, retained + recovered = method M, recovered - lost = method M - greedy M, on pairs of
    answers to the same true list (repeated strings, weak L5 matches, cut answers among them)."""
    for gold, greedy_text, greedy_finish, method_text, method_finish in _cases(800, seed=11):
        g_m = score_answer(gold, greedy_text, greedy_finish)["m"]
        s_m = score_answer(gold, method_text, method_finish)["m"]
        t = transitions(matched_gold_indices(gold, greedy_text, greedy_finish), matched_gold_indices(gold, method_text, method_finish))
        retained, recovered, lost = len(t["retained"]), len(t["recovered"]), len(t["lost"])
        assert retained + lost == g_m and retained + recovered == s_m and recovered - lost == s_m - g_m
