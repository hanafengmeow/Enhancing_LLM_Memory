"""The open question: the old team's open-model prompt, word for word
(config/prompts/open_question.json), and how a true author list is written as
an answer ("Name; Name; Name", as the prompt asks). The answer is read by the
scorer in authorship/metrics/recall.py.
"""

from __future__ import annotations

import json

from ...common.config import read_prompt

PROMPT_FILE = "open_question.json"


def open_messages(title: str, year) -> list[dict]:
    """A system message and a user message."""
    p = json.loads(read_prompt(PROMPT_FILE))
    return [
        {"role": "system", "content": p["system"]},
        {"role": "user", "content": p["user"].format(title=title, year=year)},
    ]


def true_list_text(authors: list[str]) -> str:
    """The true authors in the format the prompt asks for."""
    return "; ".join(authors)
