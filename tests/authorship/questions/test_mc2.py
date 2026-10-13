"""The 2-option MC question (ours, for the MC contrast vectors)."""

from elm.authorship.questions.mc2 import mc2_text

TITLE = "A Study of Something"
YEAR = 2015
OPTIONS = [["A. One", "B. Two"], ["C. Three"]]


def test_mc2_text():
    text = mc2_text(TITLE, YEAR, OPTIONS[0], OPTIONS[1])
    assert text.rstrip().endswith("Answer:")
    assert "A: A. One, B. Two" in text and "B: C. Three" in text
