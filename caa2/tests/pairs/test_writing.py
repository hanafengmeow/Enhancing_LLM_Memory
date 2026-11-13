"""writing.py: the two writings of each side, the name style, the repeated names, the token counts; the worked
example of docs/designdoc.md Step 1 ('Tree-structured proportional hazards regression modeling.')."""

import pytest

from caa2.pairs import writing
from caa2.pairs.results import FULL, INITIALS, MIXED, NONE
from shared_core.prompt import open_prompt

AHN = ["H. Ahn", "Wei-Yin Loh"]
ZHANG = ["Heping Zhang", "David C. Thomas"]


def test_the_worked_example_is_written_both_ways():
    assert writing.joined(AHN) == "H. Ahn; Wei-Yin Loh" and writing.rewritten(AHN) == "H. Ahn; W. Loh"
    assert writing.joined(ZHANG) == "Heping Zhang; David C. Thomas" and writing.rewritten(ZHANG) == "H. Zhang; D. Thomas"


def test_rewriting_keeps_particles_and_undotted_initials_and_single_words():
    assert writing.rewritten(["J. W. H. van Ommen", "P S Aleksandrov", "Arndt"]) == "J. van Ommen; P. Aleksandrov; Arndt"
    assert writing.rewritten([]) == ""


@pytest.mark.parametrize("names, expected", [
    (["H. Ahn", "W. Loh"], INITIALS), (["Heping Zhang", "David C. Thomas"], FULL), (AHN, MIXED), ([], NONE),
    (["Arndt"], INITIALS),                     # a one-word name: no first name, not full
    (["H.-P. Lee", "W.M. Lastname"], INITIALS),
])
def test_style(names, expected):
    assert writing.style(names) == expected


def test_duplicates_count_repeats_after_rewriting():
    names = ["Wei Zhang", "W. Zhang", "Siljan Siljan"]
    assert writing.duplicates(names) == 0
    from shared_core.authorship.names import initial_surnames
    assert writing.duplicates(initial_surnames(names)) == 1


def test_pair_texts_holds_x_both_writings_styles_and_counts(tokenizer):
    paper = {"title": "Tree-structured proportional hazards regression modeling.", "year": 1994, "authors": AHN}
    row = {"generated_text": "Heping Zhang; David C. Thomas", "names": ZHANG}
    t = writing.pair_texts(tokenizer, paper, row)
    assert t["x_text"] == open_prompt(tokenizer, paper["title"], 1994) and "Tree-structured" in t["x_text"]
    assert t["x_text"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")       # thinking off, the answer begins
    assert (t["y_plus"], t["y_plus_rewritten"], t["y_plus_style"]) == ("H. Ahn; Wei-Yin Loh", "H. Ahn; W. Loh", MIXED)
    assert (t["y_minus"], t["y_minus_rewritten"], t["y_minus_style"]) == ("Heping Zhang; David C. Thomas", "H. Zhang; D. Thomas", FULL)
    assert t["authors"] == AHN and t["y_minus_names"] == ZHANG
    assert (t["n_dup_y_minus"], t["n_dup_rewriting"], t["styles_differ"], t["same_text"]) == (0, 0, 1, 0)
    assert t["n_tokens_x"] > t["n_tokens_y_minus"] > t["n_tokens_y_minus_rewritten"] > 0
    assert t["n_tokens_y_plus"] == len(tokenizer("H. Ahn; Wei-Yin Loh", add_special_tokens=False)["input_ids"])


def test_the_two_duplicate_counts_separate_the_models_repeats_from_the_rewritings(tokenizer):
    paper = {"title": "T", "year": 2000, "authors": ["A. B"]}
    both = writing.pair_texts(tokenizer, paper, {"generated_text": "x", "names": ["Edward McAuley", "Edward McAuley", "Wei Zhang", "W. Zhang"]})
    assert (both["n_dup_y_minus"], both["n_dup_rewriting"]) == (1, 1)
    own = writing.pair_texts(tokenizer, paper, {"generated_text": "x", "names": ["W. Zhang", "W. Zhang"]})
    assert (own["n_dup_y_minus"], own["n_dup_rewriting"]) == (1, 0)


def test_pair_texts_of_a_refusal_and_of_identical_sides(tokenizer):
    paper = {"title": "T", "year": 2000, "authors": ["J. Hollifield"]}
    t = writing.pair_texts(tokenizer, paper, {"generated_text": "I cannot provide the authors.", "names": []})
    assert (t["y_minus_rewritten"], t["y_minus_style"], t["n_tokens_y_minus_rewritten"], t["styles_differ"]) == ("", NONE, 0, 1)
    same = writing.pair_texts(tokenizer, paper, {"generated_text": "J. Hollifield", "names": ["J. Hollifield"]})
    assert (same["same_text"], same["styles_differ"]) == (1, 0)
