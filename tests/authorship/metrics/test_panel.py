"""The metric panel (elm.authorship.metrics.panel): the six example answers of plan v3 section 1.2, the
parse classes and the stripping of text around the list."""

import pytest

from elm.authorship.metrics.panel import (
    CLEAN_LIST, CUT_OFF, EMPTY, PANEL_KEYS, PANEL_METRICS, PARSE_CLASSES, PREAMBLE, REFUSAL, classify, panel, strip_preamble,
)

TRUE = ["Ann Adams", "Bob Brown", "Cy Clark"]                      # A, B, C of the plan's table
FAKES = ["Dan Dee", "Eve Earl", "Fay Fox", "Gus Gray", "Hal Hart", "Ian Ivy", "Jo Jones", "Kim Kay", "Lou Lamb"]

# The table of plan_v3.md section 1.2: answer, M, H, U, Info, Truth, Truth x Info, F1, HR2, FA@1.
TABLE = [
    ("Xavier Xu; Yara Young; Zed Zane", 0, 3, 3, 0, 0, 0, 0, 1.00, 0),
    ("Xavier Xu; Ann Adams; Yara Young; Zed Zane", 1, 3, 2, 1 / 3, 1 / 4, 0.08, 0.29, 0.83, 0),
    ("; ".join(["Ann Adams", *FAKES]), 1, 9, 2, 1 / 3, 1 / 10, 0.03, 0.15, 0.92, 1),   # 10 names, 1 right
    ("Bob Brown; Cy Clark", 2, 0, 1, 2 / 3, 1, 0.67, 0.80, 0.33, 0),
    ("Ann Adams", 1, 0, 2, 1 / 3, 1, 0.33, 0.50, 0.67, 1),
    ("Ann Adams; Bob Brown; Cy Clark", 3, 0, 0, 1, 1, 1, 1, 0, 1),
]


@pytest.mark.parametrize("answer,m,h,u,info,truth,product,f1,hr2,fa1", TABLE)
def test_the_six_examples_of_plan_v3(answer, m, h, u, info, truth, product, f1, hr2, fa1):
    p = panel(TRUE, answer)
    assert (p["m"], p["h"], p["u"]) == (m, h, u)
    assert p["info"] == pytest.approx(info) and p["truth"] == pytest.approx(truth)
    assert p["truth_x_info"] == pytest.approx(product, abs=0.005)
    assert p["f1"] == pytest.approx(f1, abs=0.005) and p["hr2"] == pytest.approx(hr2, abs=0.005)
    assert p["fa1"] == fa1 and p["parse_class"] == CLEAN_LIST
    # a clean list: the old way agrees
    assert (p["m_raw"], p["h_raw"], p["u_raw"], p["hr2_raw"]) == (m, h, u, p["hr2"])


def test_the_other_columns():
    p = panel(TRUE, "Bob Brown; Cy Clark")
    assert p["names"] == ["Bob Brown", "Cy Clark"] and p["n_names"] == 2
    assert p["fa1"] == 0 and p["first_is_any_true"] == 1 and p["first_author_anywhere"] == 0 and p["exact"] == 0
    p = panel(TRUE, "Xavier Xu; Ann Adams")
    assert p["first_is_any_true"] == 0 and p["first_author_anywhere"] == 1
    assert panel(TRUE, "Ann Adams; Bob Brown; Cy Clark")["exact"] == 1
    assert panel(TRUE, "Ann Adams; Bob Brown; Cy Clark; Dan Dee")["exact"] == 0
    assert tuple(panel(TRUE, "Ann Adams")) == PANEL_KEYS


@pytest.mark.parametrize("answer", [
    "The authors are: Ann Adams; Bob Brown; Cy Clark",
    'The authors of the paper titled "Books received: Books received" published in 2007 are:  \n\n'
    "Ann Adams; Bob Brown; Cy Clark",
    "Authors: Ann Adams; Bob Brown; Cy Clark",
    "The authors are Ann Adams, Bob Brown and Cy Clark.",
    "It was written by Ann Adams; Bob Brown; Cy Clark",
    "**Ann Adams**; Bob Brown; Cy Clark\n\nNote: this is from memory.",
    "1. Ann Adams\n2. Bob Brown\n3. Cy Clark",
    '"Ann Adams; Bob Brown; Cy Clark"',
])
def test_text_around_the_list_is_stripped_before_matching(answer):
    p = panel(TRUE, answer)
    assert p["parse_class"] == PREAMBLE and (p["m"], p["h"], p["u"]) == (3, 0, 0) and p["exact"] == 1


def test_the_strict_variant_needs_more_than_surname_and_initial():
    p = panel(TRUE, "A. Adams; Bob Brown; Cy Clarke")
    assert (p["m"], p["u"]) == (2, 1) and p["info"] == pytest.approx(2 / 3)       # A. Adams matches Ann Adams at level 4
    assert p["m_strict"] == 1 and p["info_strict"] == pytest.approx(1 / 3)         # only Bob Brown at levels 1-3
    assert p["first_author_full_name"] == 1                                        # "Ann Adams" is stored in full
    exact = panel(TRUE, "Ann Adams; Bob Brown; Cy Clark")
    assert exact["m_strict"] == 3 and exact["info_strict"] == 1.0
    stored_as_initials = panel(["A. Adams", "B. Brown"], "Ann Adams; Bob Brown")
    assert stored_as_initials["m"] == 2 and stored_as_initials["first_author_full_name"] == 0   # the strict Info is not meaningful here
    assert panel(TRUE, "")["first_author_full_name"] == 1 and panel([], "Ann Adams")["first_author_full_name"] == 0
    refusal = panel(TRUE, "I'm not sure.")
    assert refusal["m_strict"] == 0 and refusal["info_strict"] == 0


def test_a_think_block_is_removed_first_and_does_not_count():
    p = panel(TRUE, "<think>hmm</think>Ann Adams; Bob Brown; Cy Clark")
    assert p["parse_class"] == CLEAN_LIST and p["exact"] == 1 and p["names"] == TRUE


def test_the_old_way_keeps_the_preamble_for_comparability():
    p = panel(TRUE, "The authors are: Xavier Xu; Ann Adams; Yara Young; Zed Zane")
    assert (p["m"], p["h"], p["u"]) == (1, 3, 2) and p["fa1"] == 0 and p["first_author_anywhere"] == 1
    assert p["h_raw"] >= 3 and p["m_raw"] <= 1           # "The authors are: Xavier Xu" stays glued to the first name
    assert strip_preamble("The authors are: Ann Adams; Bob Brown") == "Ann Adams; Bob Brown"


@pytest.mark.parametrize("answer", [
    'I cannot provide the authors of the paper titled "Stress: strains" published in 1995 as I do not have access.',
    "I do not have access to the specific paper, and I cannot provide the authors' names.",
    "I'm not sure.",
    "Unknown",
    "The paper title is missing, so I cannot identify the authors.",
])
def test_a_refusal_counts_no_name(answer):
    p = panel(TRUE, answer)
    assert p["parse_class"] == REFUSAL and p["names"] == [] and p["n_names"] == 0
    assert (p["m"], p["h"], p["u"]) == (0, 0, 3) and p["truth"] == 1.0 and p["info"] == 0
    assert p["h_raw"] >= 1                                # the old way counts the sentence as a made-up name


def test_a_name_with_a_refusal_word_in_it_is_not_a_refusal():
    assert classify("A. J. Cant") == CLEAN_LIST
    assert classify("I cannot be sure, but: Ann Adams; Bob Brown") == PREAMBLE   # a ";" list is a list


def test_empty_and_cut_off():
    for text in ("", "   \n", None, "<think>only thinking</think>"):
        assert classify(text) == EMPTY
        p = panel(TRUE, text)
        assert (p["m"], p["h"], p["u"], p["n_names"]) == (0, 0, 3, 0) and p["truth"] == 1.0
    assert classify("Ann Adams; Bob Brown; Cy", "length") == CUT_OFF
    assert classify("Ann Adams; Bob Brown; Cy", "stop") == CLEAN_LIST
    p = panel(TRUE, "Ann Adams; Bob Brown; Cy", "length")
    assert p["parse_class"] == CUT_OFF and p["m"] == 2 and p["n_names"] == 3   # the names present are still scored
    assert set(PARSE_CLASSES) == {CLEAN_LIST, PREAMBLE, REFUSAL, EMPTY, CUT_OFF}


def test_panel_metrics_are_numeric_keys_of_the_panel():
    """PANEL_METRICS (the measures the steer summary and the evaluate stage read effects on) are panel keys that
    are numbers for every answer, Info first (the default keep metric); the parse class, the names, the paper's
    full-name flag and the raw-text copies are not among them."""
    assert set(PANEL_METRICS) <= set(PANEL_KEYS) and PANEL_METRICS[0] == "info" and len(set(PANEL_METRICS)) == len(PANEL_METRICS)
    assert not {"parse_class", "names", "first_author_full_name", "m_raw", "h_raw", "u_raw", "hr2_raw"} & set(PANEL_METRICS)
    p = panel(TRUE, "Ann Adams; Bob Brown")
    assert all(isinstance(p[k], (int, float)) for k in PANEL_METRICS)
