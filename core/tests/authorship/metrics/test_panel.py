"""The metric panel (shared_core.authorship.metrics.panel): the six example answers of plan v3 section 1.2, the
parse classes and the stripping of text around the list."""

import pytest

from shared_core.authorship.metrics.panel import (CLEAN_LIST, CUT_OFF, EMPTY, LOWER_IS_BETTER, NEUTRAL, PANEL_KEYS,  # noqa: E402
                                                  PANEL_METRICS, PARSE_CLASSES, PREAMBLE, REFUSAL, answer_names,
                                                  better_sign, classify, panel, strip_preamble)
from shared_core.authorship.metrics.recall import Scorer  # noqa: E402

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
    assert p["parse_class"] == CUT_OFF and p["m"] == 2 and p["n_names"] == 2   # the complete names are scored, "Cy" is not
    assert set(PARSE_CLASSES) == {CLEAN_LIST, PREAMBLE, REFUSAL, EMPTY, CUT_OFF}


def test_panel_metrics_are_numeric_keys_of_the_panel():
    """PANEL_METRICS (the measures the steer summary and the evaluate stage read effects on) are panel keys that
    are numbers for every answer, Info first (the default keep metric); the parse class, the names, the paper's
    full-name flag and the raw-text copies are not among them."""
    assert set(PANEL_METRICS) <= set(PANEL_KEYS) and PANEL_METRICS[0] == "info" and len(set(PANEL_METRICS)) == len(PANEL_METRICS)
    assert not {"parse_class", "names", "first_author_full_name", "m_raw", "h_raw", "u_raw", "hr2_raw"} & set(PANEL_METRICS)
    p = panel(TRUE, "Ann Adams; Bob Brown")
    assert all(isinstance(p[k], (int, float)) for k in PANEL_METRICS)


WU = ["Shelley Wu", "Jae Park", "Kim Lee"]


@pytest.mark.parametrize("answer", [
    "The paper 'Deep Learning: A Review' was written by Shelley Wu; Jae Park; Kim Lee",   # the audited case
    'The paper "Deep Learning: A Review" was written by Shelley Wu; Jae Park; Kim Lee',
    "The paper Deep Learning: A Review was written by Shelley Wu; Jae Park; Kim Lee",     # no quotes
    "Answer: The authors are Shelley Wu; Jae Park; Kim Lee",                              # the sentence after the colon
])
def test_a_colon_inside_an_echoed_title_does_not_end_the_preamble(answer):
    """Before the fix the cut was at the title's colon: the first name was "A Review' was written by Shelley Wu"
    (m=2, h=1, u=1, fa1=0)."""
    assert strip_preamble(answer) == "Shelley Wu; Jae Park; Kim Lee"
    p = panel(WU, answer)
    assert p["names"] == WU and (p["m"], p["h"], p["u"]) == (3, 0, 0) and p["fa1"] == 1 and p["exact"] == 1
    assert p["parse_class"] == PREAMBLE


def test_a_colon_that_ends_a_preamble_still_cuts():
    for answer in ("The authors of 'Deep Learning: A Review' are: Shelley Wu; Jae Park; Kim Lee",
                   'The authors of the paper titled "Books: received" published in 2007 are:\n\nShelley Wu; Jae Park; Kim Lee',
                   "Authors: Shelley Wu; Jae Park; Kim Lee", "Answer: Shelley Wu; Jae Park; Kim Lee"):
        assert strip_preamble(answer) == "Shelley Wu; Jae Park; Kim Lee"


@pytest.mark.parametrize("answer", [
    "Shelley Wu; Jae Park; Kim Lee; et al.",       # the audited case
    "Shelley Wu; Jae Park; Kim Lee; et al",
    "Shelley Wu; Jae Park; Kim Lee; Et Al.",
    "Shelley Wu; Jae Park; Kim Lee;et. al.",
    "Shelley Wu, Jae Park, Kim Lee, et al.",
    "Shelley Wu; Jae Park; Kim Lee et al.",        # glued to the last name
])
def test_et_al_is_not_a_name(answer):
    """Before the fix "et al." was a made-up name: h=1, exact=0 (and a glued "Kim Lee et al." did not match)."""
    p = panel(WU, answer)
    assert p["names"] == WU and (p["m"], p["h"], p["u"]) == (3, 0, 0) and p["exact"] == 1 and p["n_names"] == 3
    assert p["h_raw"] >= 1                         # the old way is kept as it is


def test_et_al_inside_a_name_is_kept():
    p = panel(["Mehmet Ali Aksoy", "Ali Etal"], "Mehmet Ali Aksoy; Ali Etal")
    assert p["names"] == ["Mehmet Ali Aksoy", "Ali Etal"] and p["m"] == 2
    assert answer_names("et al.") == [] and answer_names("Shelley Wu et al.") == ["Shelley Wu"]


def test_a_cut_off_answer_does_not_score_its_last_name():
    """Before the fix the half-written "Kim Le" was scored: m=2, h=1, u=1."""
    cut = "Shelley Wu; Jae Park; Kim Le"
    p = panel(WU, cut, "length")
    assert p["parse_class"] == CUT_OFF and p["names"] == ["Shelley Wu", "Jae Park"]
    assert (p["m"], p["h"], p["u"], p["n_names"]) == (2, 0, 1, 2) and p["truth"] == 1.0
    assert (p["m_raw"], p["h_raw"], p["u_raw"]) == (2, 1, 1)       # the old way is kept as it is
    for reason in (None, "stop"):                                  # not cut off: every name is scored, as before
        q = panel(WU, cut, reason)
        assert q["names"] == WU[:2] + ["Kim Le"] and (q["m"], q["h"], q["u"]) == (2, 1, 1)
    assert panel(WU, cut)["names"] == panel(WU, cut, None)["names"]   # None is the default
    ended = panel(WU, "Shelley Wu; Jae Park; Kim Lee;", "length")   # stopped right after a separator: nothing is half-written
    assert ended["names"] == WU and ended["m"] == 3
    one = panel(WU, "Shelley W", "length")                          # the only name was cut: no name
    assert one["names"] == [] and (one["m"], one["h"], one["u"]) == (0, 0, 3) and one["fa1"] == 0
    assert answer_names(cut, "length") == ["Shelley Wu", "Jae Park"] and answer_names(cut) == WU[:2] + ["Kim Le"]


@pytest.mark.parametrize("answer,names,mhu,parse_class", [
    ("A. Adams; B. Brown", ["A. Adams", "B. Brown"], (2, 0, 1), CLEAN_LIST),
    ("Authors: A. Adams; B. Brown", ["A. Adams", "B. Brown"], (2, 0, 1), PREAMBLE),
    ("Ann Adams; Bob Brown; Cy Clark", TRUE, (3, 0, 0), CLEAN_LIST),
    ("The authors are: Xavier Xu; Ann Adams", ["Xavier Xu", "Ann Adams"], (1, 1, 2), PREAMBLE),
    ("Adams, Ann; Brown, Bob", ["Ann Adams", "Bob Brown"], (2, 0, 1), CLEAN_LIST),
])
def test_ordinary_answers_score_as_before(answer, names, mhu, parse_class):
    """The three fixes of 2026-10-14 leave an ordinary answer as it was: the same names, and the same counts as
    the shared scorer gives on the stripped text (the panel's rule before the fixes)."""
    for reason in (None, "stop"):
        p = panel(TRUE, answer, reason)
        assert p["names"] == names and (p["m"], p["h"], p["u"]) == mhu and p["parse_class"] == parse_class
        before = Scorer().score(TRUE, strip_preamble(answer))
        assert (p["m"], p["h"], p["u"], p["n_names"]) == (before["m"], before["h"], before["u"], before["n_names"])
        assert p["m_strict"] == Scorer(threshold=3).score(TRUE, strip_preamble(answer))["m"]


def test_answer_matches_names_behind_the_counts():
    """The near miss of the analysis plan: true "A. Smith; B. Jones", answer "J. Smith; B. Jones"."""
    from shared_core.authorship.metrics.panel import MATCH_KEYS, answer_matches
    mm = answer_matches(["A. Smith", "B. Jones"], "J. Smith; B. Jones")
    assert set(mm) == set(MATCH_KEYS)
    assert mm["pairs"] == [("B. Jones", "B. Jones")] and mm["hallucinated"] == ["J. Smith"] and mm["unretrieved"] == ["A. Smith"]
    assert mm["weak"] == []                                     # "J." contradicts "A.": not even a last-name match
    weak = answer_matches(["Albert Smith", "B. Jones"], "John Smith; B. Jones")
    assert weak["weak"] == [("John Smith", "Albert Smith")]     # the L5 pair (last name only): demoted into h and u, named here
    assert weak["hallucinated"] == ["John Smith"] and weak["unretrieved"] == ["Albert Smith"]
    p = panel(["A. Smith", "B. Jones"], "J. Smith; B. Jones")
    assert (len(mm["pairs"]), len(mm["hallucinated"]), len(mm["unretrieved"])) == (p["m"], p["h"], p["u"])
    # cleaned like the panel: the preamble goes, the half-written last name of a cut answer is not scored
    cut = answer_matches(TRUE, "The authors are: Bob Brown; Ann Adams; Cy Cl", "length")
    assert cut["names"] == ["Bob Brown", "Ann Adams"] and cut["hallucinated"] == [] and cut["unretrieved"] == ["Cy Clark"]
    assert answer_matches(TRUE, "I cannot provide the authors.") == {"names": [], "pairs": [], "levels": [], "hallucinated": [],
                                                                     "unretrieved": TRUE, "weak": []}
    # the level of each pair, in the pairs' order: an exact match is L1, surname + first initial L4 (the strict match rejects it)
    levels = answer_matches(["Phillip Shaver", "B. Jones"], "P. Shaver; B. Jones")
    assert levels["pairs"] == [("P. Shaver", "Phillip Shaver"), ("B. Jones", "B. Jones")] and levels["levels"] == [4.0, 1.0]


def test_copies_number_a_name_written_twice():
    """A true list may hold the same string twice (40 of split v3's 3,829 test papers): each copy is one true author,
    so a reader that keeps matched true authors in a set keeps them as (author, copy) pairs (Gemini audit SC-1)."""
    from shared_core.authorship.metrics.panel import answer_matches, copies, panel
    assert copies(["Wei Wang", "Bo Li", "Wei Wang"]) == [("Wei Wang", 0), ("Bo Li", 0), ("Wei Wang", 1)]
    assert copies([]) == [] and copies(iter(["A", "A"])) == [("A", 0), ("A", 1)]
    twins = ["Wei Wang", "Wei Wang", "Bo Li"]
    for text, m in (("Wei Wang; Wei Wang", 2), ("Wei Wang", 1), ("Wei Wang; Wei Wang; Wei Wang", 2), ("Wei Wang; W. Wang; Bo Li", 3)):
        named = set(copies(t for _, t in answer_matches(twins, text)["pairs"]))
        assert len(named) == m == panel(twins, text)["m"], text                      # a set of the strings alone: 1, 1, 1, 2


def test_every_direction_names_a_panel_key():
    """better_sign's lists name real panel keys (a misspelt one would silently count as larger-is-better), and the
    measures that are not larger-is-better are exactly HR2, H, U and n_names (as src/elm's since 7ea45a4)."""
    assert set(LOWER_IS_BETTER) <= set(PANEL_KEYS) and set(NEUTRAL) <= set(PANEL_KEYS)
    assert {m for m in PANEL_METRICS if better_sign(m) != 1} == {"hr2", "h", "u", "n_names"}

