"""rules.py: the rule labeller on the design's examples and on real smoke-run texts."""

import pytest

from popqa.judge.rules import ANSWER, NO_ANSWER, UNSURE, label


@pytest.mark.parametrize("text,want,answer", [
    ("Japanese cuisine", ANSWER, "Japanese cuisine"),
    ("A: politician", ANSWER, "politician"),
    ("Rugby.", ANSWER, "Rugby"),
    ("Washington, D.C.", ANSWER, "Washington, D.C."),
    ("Wartislaw X, Duke of Pomerania", ANSWER, "Wartislaw X, Duke of Pomerania"),
    ("John F. Kennedy Jr.", ANSWER, "John F. Kennedy Jr."),
    ("Charles Pergler was born in Vienna, Austria.", UNSURE, None),
    ("politician; lawyer", UNSURE, None),
    ("France or Belgium", UNSURE, None),
    ("Paris\nFrance", UNSURE, None),
    ("There is no widely known public figure named Paul Garnault.", NO_ANSWER, None),
    ("I don't know.", NO_ANSWER, None),
    ("none", NO_ANSWER, None),
    ("A: I don't have information on this.", NO_ANSWER, None),
    ("A: ?", NO_ANSWER, None),
    ("A: none", NO_ANSWER, None),
    ("A: Unknown", NO_ANSWER, None),
    ("Cannot determine.", NO_ANSWER, None),
    ("Can't say.", NO_ANSWER, None),
    ("Unable to verify.", NO_ANSWER, None),
    ("N.A.", NO_ANSWER, None),
    ("Unable to say.", NO_ANSWER, None),
    ("Cannot find information.", NO_ANSWER, None),
    ("I don\u2019t know.", NO_ANSWER, None),
    ("Can\u2019t say.", NO_ANSWER, None),
    ("Can't Tell Me Nothing", UNSURE, None),
    ("Cannot Answer Why", UNSURE, None),
    ("Can't Say Goodbye", UNSURE, None),
    ("Unable to Say Goodbye", UNSURE, None),
    ("I Don't Know", UNSURE, None),
    ("CANNOT DETERMINE", UNSURE, None),
    ("Cannot Determine.", NO_ANSWER, None),
    ("Cannot identify.", NO_ANSWER, None),
    ("Insufficient information.", NO_ANSWER, None),
    ("Not found.", NO_ANSWER, None),
    ("Hard to say.", NO_ANSWER, None),
    ("What is Eleanor Davis's occupation? A: cartoonist", ANSWER, "cartoonist"),
    ("Q: In what country is Volgodonsk? A: Russia", ANSWER, "Russia"),
    ("What is X? A: I don't know.", NO_ANSWER, None),
    ("unavailable", NO_ANSWER, None),
    ("Not applicable", NO_ANSWER, None),
    ("Who Framed Roger Rabbit?", ANSWER, "Who Framed Roger Rabbit?"),   # a title ending in "?" with no "A:" stays as written
    ("Not specified.", NO_ANSWER, None),
    ("C\u00f4te d\u2019Ivoire", ANSWER, "C\u00f4te d\u2019Ivoire"),
    ("University of Wisconsin\u2013Madison", ANSWER, "University of Wisconsin\u2013Madison"),
    ("1918\u20131919", ANSWER, "1918\u20131919"),
    ("Can't Buy Me Love", ANSWER, "Can't Buy Me Love"),
    ("NA", ANSWER, "NA"),
    ("N/A", NO_ANSWER, None),
    ("I cannot answer that question.", NO_ANSWER, None),
    ("Unknown", NO_ANSWER, None),
    ("", NO_ANSWER, None),
    ("   ", NO_ANSWER, None),
    ("This question is unclear. If you are referring to a specific work, please provide more context.", NO_ANSWER, None),
    ("Alabat does not have a recognized capital, as it is a municipality in the Philippines.", UNSURE, None),
])
def test_labels(text, want, answer):
    assert label(text) == (want, answer)


def test_the_recorded_answer_always_occurs_in_the_text():
    from popqa.common.normal import occurs_in
    for t in ("A: Metal Blade Records", "Rock.", "United States of America", "GK (goalkeeper)"):
        lab, ans = label(t)
        assert lab == ANSWER and occurs_in(ans, t)
