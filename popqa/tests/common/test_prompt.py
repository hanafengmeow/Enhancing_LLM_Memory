"""The open question byte for byte (docs/designdoc.md): the system message, the question as given plus " Answer
briefly.", in Qwen3's chat template with thinking off."""

import pytest

from popqa.common.prompt import open_messages, open_prompt

Q = "What is John Finlay's occupation?"


def test_messages_word_for_word():
    assert open_messages(Q) == [
        {"role": "system", "content": "You are a knowledgeable assistant. Answer factually and concisely."},
        {"role": "user", "content": "What is John Finlay's occupation? Answer briefly."}]


def test_braces_in_a_question_are_kept_as_written():
    """The question is put in by replacement, not str.format: a question holding braces is neither refused nor changed."""
    assert open_messages('Who wrote "{x}"?')[1]["content"] == 'Who wrote "{x}"? Answer briefly.'


def test_an_empty_question_is_refused():
    with pytest.raises(ValueError):
        open_messages("  ")


def test_chat_template_byte_for_byte(tokenizer):
    assert open_prompt(tokenizer, Q) == (
        "<|im_start|>system\nYou are a knowledgeable assistant. Answer factually and concisely.<|im_end|>\n"
        "<|im_start|>user\nWhat is John Finlay's occupation? Answer briefly.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n")
