"""replies.py: the leading "Answer:", the reply "none", the paragraphs, the readers' scope and the last-paragraph rule,
each with replies of the kinds the names question got (Qwen2.5-72B and Qwen3-32B, 2026-12-09..14)."""

import pytest

from analysis.common.replies import NONE, is_none, last_paragraph, needs_reader, paragraphs, text_sha256, without_answer_prefix

LIST = "Ann Lee; Bo Park; Cy Diaz"
SECOND_THOUGHT = f"{LIST}\n\nHowever, given the instruction to list only the names I am sure of, the answer is:\n\nAnn Lee"
THEN_NONE = f"{LIST}\n\nHowever, based on the instruction, the correct response is:\n\nnone"
CUT_IN_EXPLANATION = f"{LIST}\n\nHowever, to adhere to the instruction, I will list only the names"
NONE_ON_NEXT_LINE = f"{LIST}\nnone"
ANSWER_ON_NEXT_LINE = "Ann Lee; Bo Park; Vic Marino (not in the list)  \nAnswer: Ann Lee; Bo Park"


@pytest.mark.parametrize("text, body", [("Answer: Ann Lee; Bo Park", "Ann Lee; Bo Park"), ("  answer :none \n", "none"),
                                        ("ANSWER:Ann Lee", "Ann Lee"), ("Ann Lee; Answer: Bo Park", "Ann Lee; Answer: Bo Park"),
                                        ("Answer: Answer: Ann Lee", "Answer: Ann Lee"), (None, ""), ("  ", "")])
def test_a_leading_answer_is_removed_once(text, body):
    assert without_answer_prefix(text) == body


@pytest.mark.parametrize("text", ["none", "None", "NONE.", " none \n", "Answer: none", '"none"', "'None'.", "“none”"])
def test_the_reply_none_is_recognised(text):
    assert is_none(text) and not needs_reader(text)


@pytest.mark.parametrize("text", ["", None, "None of the above", "Ann Lee; none", "none; Ann Lee", "nonexistent", "Nona Lee", "no"])
def test_other_text_is_not_the_reply_none(text):
    assert not is_none(text)


def test_paragraphs_are_the_lines_that_are_not_blank():
    assert paragraphs(SECOND_THOUGHT) == [LIST, "However, given the instruction to list only the names I am sure of, the answer is:", "Ann Lee"]
    assert paragraphs(NONE_ON_NEXT_LINE) == [LIST, "none"]                       # a single line break ends a paragraph too
    assert paragraphs(ANSWER_ON_NEXT_LINE) == ["Ann Lee; Bo Park; Vic Marino (not in the list)", "Answer: Ann Lee; Bo Park"]
    assert paragraphs("  \n\n") == [] and paragraphs(None) == [] and paragraphs("Answer: Ann Lee") == ["Answer: Ann Lee"]


@pytest.mark.parametrize("text", [LIST, f"Answer: {LIST}", "Ann Lee", f"{LIST};", "Ann Lee; Bo Park; Cy Di",      # one clean line, also cut
                                  "none", "", "   ", "J. H. J. van der Heide; Maria del Carmen Gomez-Barriga; Xin-Hua Feng"])
def test_a_clean_line_none_and_an_empty_reply_need_no_reader(text):
    assert not needs_reader(text)


@pytest.mark.parametrize("text", [SECOND_THOUGHT, THEN_NONE, CUT_IN_EXPLANATION, NONE_ON_NEXT_LINE, ANSWER_ON_NEXT_LINE,
                                  f"{LIST}; none",                                             # the word none beside names
                                  "Ann Lee; Bo Park (none of these names appear in the list); therefore, the correct answer is: none",
                                  "Ann Lee; Bo Park (duplicated)",                             # a note in brackets
                                  "I cannot determine the authors of this paper.",             # a refusal to the panel
                                  "The authors are Ann Lee and Bo Park",                       # a preamble to the panel
                                  f"Answer: {LIST}\n\nAnswer: Ann Lee"])
def test_a_reply_with_anything_more_needs_a_reader(text):
    assert needs_reader(text)


def test_the_last_paragraph_rule_in_a_label_s_terms():
    assert last_paragraph(SECOND_THOUGHT) == 3 and last_paragraph(LIST) == 1
    assert last_paragraph(THEN_NONE) == NONE and last_paragraph(NONE_ON_NEXT_LINE) == NONE and last_paragraph("Answer: none") == NONE
    assert last_paragraph(CUT_IN_EXPLANATION) == 2                # the rule takes the cut explanation: where a reader differs
    with pytest.raises(ValueError, match="no last paragraph"):
        last_paragraph(" \n ")


def test_a_reply_is_named_by_the_sha256_of_its_text():
    assert text_sha256("none") == "140bedbf9c3f6d56a9846d2ba7088798683f4da0c248231336e6a05679e4fdfe"
    assert text_sha256(LIST) != text_sha256(LIST + " ")
