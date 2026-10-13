"""questions/__init__.py: the 4-option question of each MC mode."""

from elm.authorship.questions import mc_question_text
from elm.authorship.questions.mc4 import mc4_text
from elm.authorship.questions.mc4_no_title import mc4_text_no_title

TITLE = "A Study of Something"
YEAR = 2015
OPTIONS = [["A. One", "B. Two"], ["C. Three"], ["D. Four", "E. Five"], ["F. Six"]]


def test_mc_question_text_picks_the_template_by_mode():
    paper = {"title": TITLE, "year": YEAR, "field": "physics"}
    assert mc_question_text("no_title", paper, OPTIONS) == mc4_text_no_title("physics", YEAR, OPTIONS)
    for mode in ("random_field", "same_field_swap", "collaborator_swap"):
        assert mc_question_text(mode, paper, OPTIONS) == mc4_text(TITLE, YEAR, OPTIONS)
