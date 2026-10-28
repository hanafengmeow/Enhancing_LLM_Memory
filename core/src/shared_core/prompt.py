"""The open question in the model's chat template (from elm.stages.filter.results.open_prompt: here, since
the core's llm/ and authorship/ do not import each other)."""

from __future__ import annotations

from .authorship.questions.open import open_messages
from .llm.chat import render_chat


def open_prompt(tokenizer, title: str, year) -> str:
    """The open question of one paper (authorship/questions/open.open_messages) in the model's chat template
    (llm/chat.render_chat, thinking as in models.yaml), ending where the answer begins: the one prompt of Step 1's
    answers, the gap candidates, the vectors' typical norm and open-answer texts, the steered answers and E6. Here
    because llm/ and authorship/ may not import each other, and every stage that asks the question again comes after
    Step 1. Example: ``open_prompt(tok, "Attention Is All You Need", 2017)``."""
    return render_chat(tokenizer, open_messages(title, year))

