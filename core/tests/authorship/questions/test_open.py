"""The open question (the old team's prompt)."""

from shared_core.authorship.questions.open import open_messages  # noqa: E402

TITLE = "A Study of Something"
YEAR = 2015


def test_open_messages():
    msgs = open_messages(TITLE, YEAR)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert TITLE in msgs[1]["content"]
    assert str(YEAR) in msgs[1]["content"]
    assert "semicolon" in msgs[1]["content"]
