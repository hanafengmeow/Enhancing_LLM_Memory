"""The open question (the old team's prompt) and how a true list is written as an answer."""

from elm.authorship.questions.open import open_messages, true_list_text

TITLE = "A Study of Something"
YEAR = 2015


def test_open_messages():
    msgs = open_messages(TITLE, YEAR)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert TITLE in msgs[1]["content"]
    assert str(YEAR) in msgs[1]["content"]
    assert "semicolon" in msgs[1]["content"]


def test_true_list_text_is_a_semicolon_list():
    assert true_list_text(["Ann Lee", "Bo Chen"]) == "Ann Lee; Bo Chen"
