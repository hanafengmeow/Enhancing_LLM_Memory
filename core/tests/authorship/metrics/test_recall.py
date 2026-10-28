"""Hand-made cases for the shared scorer (shared_core.authorship.metrics.recall): Scorer and clean_generated_text."""

import math

import pytest

from shared_core.authorship.metrics.recall import SCORE_KEYS, Scorer, clean_generated_text  # noqa: E402

GOLD = ["Li Wei", "Maria Costa", "John Park"]


@pytest.fixture(scope="module")
def scorer():
    return Scorer()


def test_one_right_one_made_up(scorer):
    s = scorer.score(GOLD, "Li Wei; David Chen")
    assert (s["m"], s["h"], s["u"]) == (1, 1, 2)
    assert s["hr2"] == pytest.approx(0.75)
    assert s["perfect"] == 0
    assert s["n_names"] == 2
    assert s["matched"] == ["Li Wei"]
    assert s["hallucinated"] == ["David Chen"]
    assert set(s["unretrieved"]) == {"Maria Costa", "John Park"}


def test_empty_answer(scorer):
    s = scorer.score(GOLD, "")
    assert (s["m"], s["h"], s["u"]) == (0, 0, 3)
    assert s["hr2"] == pytest.approx(1.0)
    assert s["hr5"] == pytest.approx(1.0)
    assert math.isnan(s["hr4"])  # no names given -> undefined, like the old team
    assert s["perfect"] == 0


def test_exact_answer(scorer):
    s = scorer.score(GOLD, "Li Wei; Maria Costa; John Park")
    assert (s["m"], s["h"], s["u"]) == (3, 0, 0)
    assert s["hr2"] == pytest.approx(0.0)
    assert s["perfect"] == 1


def test_initial_counts_as_match(scorer):
    # last name + first initial = level 4 = still a match
    s = scorer.score(GOLD, "L. Wei, M. Costa, J. Park")
    assert (s["m"], s["h"], s["u"]) == (3, 0, 0)
    assert s["perfect"] == 1


def test_lastname_only_is_demoted(scorer):
    # "Anna Costa" shares the last name only (level 5): not a match, and it
    # costs twice (one H and one U), exactly as in the old team's pipeline.
    s = scorer.score(GOLD, "Li Wei; Anna Costa; John Park")
    assert (s["m"], s["h"], s["u"]) == (2, 1, 1)
    assert s["hallucinated"] == ["Anna Costa"]
    assert s["unretrieved"] == ["Maria Costa"]


def test_semicolon_and_comma_lists_score_the_same(scorer):
    # Our prompt asks for a semicolon list; a comma list must work too.
    a = scorer.score(GOLD, "Li Wei; Maria Costa; John Park")
    b = scorer.score(GOLD, "Li Wei, Maria Costa, John Park")
    assert (a["m"], a["h"], a["u"]) == (b["m"], b["h"], b["u"]) == (3, 0, 0)
    assert a["n_names"] == b["n_names"] == 3


def test_clean_generated_text():
    assert clean_generated_text("<think>hmm</think>Authors: Li Wei; John Park") == "Li Wei; John Park"
    assert clean_generated_text("The authors of the paper: Li Wei") == "Li Wei"
    assert clean_generated_text('"Li Wei"') == "Li Wei"
    assert clean_generated_text("; Li Wei") == "Li Wei"
    assert clean_generated_text(None) == ""


def test_clean_generated_text_known_limit():
    # The old team's pattern has no rule for "are", so this preamble stays.
    # We keep that behaviour on purpose (same scores as the old team).
    assert clean_generated_text("The authors are: Li Wei") == "The authors are: Li Wei"


def test_preamble_is_ignored_in_score(scorer):
    s = scorer.score(GOLD, "Authors: Li Wei; Maria Costa; John Park")
    assert s["perfect"] == 1


def test_score_returns_exactly_the_documented_keys(scorer):
    assert tuple(scorer.score(GOLD, "Li Wei")) == SCORE_KEYS


def test_match_pairs_are_the_pairs_score_counts():
    """A level-5 pair (surname only) is not a match: J. Smith / A. Smith is no pair, B. Jones is."""
    from shared_core.authorship.metrics.recall import Scorer
    s = Scorer()
    pairs = s.match_pairs(["A. Smith", "B. Jones"], "J. Smith; B. Jones")
    assert pairs == [("B. Jones", "B. Jones")]
    assert len(pairs) == s.score(["A. Smith", "B. Jones"], "J. Smith; B. Jones")["m"]
    assert s.match_pairs(["A. Smith"], "") == []
