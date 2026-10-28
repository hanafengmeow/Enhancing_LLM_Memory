"""shared_core.prompt.open_prompt: the open question in the chat template, as Step 1 asked it."""

from shared_core.authorship.questions.open import open_messages
from shared_core.llm.chat import render_chat
from shared_core.prompt import open_prompt


def test_open_prompt_is_the_open_question_in_the_chat_template(tokenizer):
    text = open_prompt(tokenizer, "Attention Is All You Need", 2017)
    assert text == render_chat(tokenizer, open_messages("Attention Is All You Need", 2017))
    assert "Attention Is All You Need" in text and "<|im_start|>assistant" in text
