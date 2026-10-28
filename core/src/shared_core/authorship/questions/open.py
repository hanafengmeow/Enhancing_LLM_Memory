"""The open question: the old team's open-model prompt, word for word
(config/prompts/open_question.json). The answer is read by the scorer in
authorship/metrics/recall.py; a candidate list written as an answer is
``names.format_list`` (the gap stage and the steer score).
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
