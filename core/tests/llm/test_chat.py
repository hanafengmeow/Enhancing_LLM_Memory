"""llm/chat.py: the chat-template wrap (needs the real tokenizer, see conftest.py)."""

from shared_core.authorship.questions.mc4 import mc_messages  # noqa: E402
from shared_core.authorship.questions.open import open_messages  # noqa: E402
from shared_core.llm.chat import render_chat, thinking_of  # noqa: E402

TITLE = "A Study of Something"
YEAR = 2015

# Qwen3 chat template with thinking off: the assistant turn is opened and an
# empty think block is written. The model's answer starts right after this.
ASSISTANT_START = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_render_chat_ends_right_before_the_answer(tokenizer):
    text = render_chat(tokenizer, mc_messages("Question?\nAnswer:"))
    assert text.endswith("Answer:<|im_end|>\n" + ASSISTANT_START)
    assert text.count("<|im_start|>assistant") == 1


def test_open_prompt_has_system_and_user(tokenizer):
    text = render_chat(tokenizer, open_messages(TITLE, YEAR))
    assert text.startswith("<|im_start|>system\nYou are a knowledgeable assistant.")
    assert f"titled '{TITLE}' which was published in {YEAR}?" in text
    assert text.endswith(ASSISTANT_START)


def test_thinking_comes_from_models_yaml():
    assert thinking_of("Qwen/Qwen3-32B") is False and thinking_of("tiny/random") is False
