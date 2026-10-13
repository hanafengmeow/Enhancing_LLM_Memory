"""The no-title control: same items as random_field, the question hides the title."""

from elm.authorship.questions.mc4 import join_names, mc4_text
from elm.authorship.questions.mc4_no_title import MODE, OPTIONS_FROM, build_no_title_items, mc4_text_no_title

TITLE = "A Study of Something"
YEAR = 2015
OPTIONS = [["A. One", "B. Two"], ["C. Three"], ["D. Four", "E. Five"], ["F. Six"]]


def test_mc4_text_no_title_hides_the_title():
    text = mc4_text_no_title("physics", YEAR, OPTIONS)
    question = text.split("Now, answer the following question:")[-1]
    assert "titled" not in question and TITLE not in text
    assert "in the field of physics which was published in 2015?" in question
    assert text.rstrip().endswith("Answer:")
    for opt in OPTIONS:
        assert join_names(opt) in question
    # everything before the final question (instructions + the two examples) is the same
    normal = mc4_text(TITLE, YEAR, OPTIONS)
    assert text.split("Now, answer the following question:")[0] == normal.split("Now, answer the following question:")[0]


def test_no_title_items_copy_random_field():
    assert MODE == "no_title" and OPTIONS_FROM == "random_field"
    rf = [{"paper_id": "p0", "mode": "random_field", "options": [["A"], ["B"], ["C"], ["D"]],
           "correct_index": 2, "correct_label": "C", "field": "physics", "year": 2000, "title": "T"}]
    nt = build_no_title_items(rf)
    assert nt[0]["mode"] == "no_title"
    assert {k: v for k, v in nt[0].items() if k != "mode"} == {k: v for k, v in rf[0].items() if k != "mode"}
    nt[0]["options"][0].append("x")                          # a real copy, not the same lists
    assert rf[0]["options"][0] == ["A"] and rf[0]["mode"] == "random_field"
