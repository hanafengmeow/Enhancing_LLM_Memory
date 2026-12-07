"""model_profile.py: every rule of the answer step that depends on the model, read from the model's own tokenizer and
chat template; for Qwen3-32B each gives what the step did before."""

import pytest

from starts_choice.answer import model_profile
from starts_choice.answer.model_profile import (GREEDY, INPUTS_MODEL, asks_stored_question, has_stored_samples,
                                                special_ids, turn_end_id, turn_end_ids)


def test_the_end_token_is_read_from_the_chat_template(tokenizer):
    """Qwen's template writes <|im_end|> after an answer: the token the Qwen3-32B runs scored, unchanged."""
    assert turn_end_id(tokenizer) == tokenizer.convert_tokens_to_ids("<|im_end|>")


def test_a_template_without_a_special_token_after_the_answer_is_refused(tokenizer, monkeypatch):
    monkeypatch.setattr(model_profile, "render_chat",
                        lambda tok, messages, add_generation_prompt: "Q: x\nA: " + model_profile.MARKER + "\nthanks")
    with pytest.raises(ValueError, match="no special token right after an answer"):
        turn_end_id(tokenizer)
    monkeypatch.setattr(model_profile, "render_chat", lambda tok, messages, add_generation_prompt: "no answer here")
    with pytest.raises(ValueError, match="does not write an assistant answer"):
        turn_end_id(tokenizer)


def test_special_ids_are_the_named_and_the_added_special_tokens(tokenizer):
    ids = special_ids(tokenizer)
    assert {tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|im_start|>", "<|endoftext|>")} <= ids
    assert tokenizer("Smith", add_special_tokens=False)["input_ids"][0] not in ids


def test_greedy_is_plain_greedy():
    """No sampling and no repetition penalty, whatever a model's generation_config holds (code review P1, 2026-12-07)."""
    assert GREEDY == {"do_sample": False, "temperature": None, "top_p": None, "top_k": None, "repetition_penalty": 1.0}


def test_only_the_inputs_model_checks_the_stored_question_and_has_stored_samples():
    assert INPUTS_MODEL == "qwen3-32b"
    assert asks_stored_question("qwen3-32b") and has_stored_samples("qwen3-32b")
    for other in ("qwen2.5-72b", "gemma-4-31b"):
        assert not asks_stored_question(other) and not has_stored_samples(other)


def test_qwen_ends_every_answer_with_im_end(tokenizer):
    """Qwen's template writes <|im_end|> after a final and after an earlier answer: one stop token, already in its
    generation_config, so the Qwen runs' continuations are unchanged."""
    assert turn_end_ids(tokenizer) == {tokenizer.convert_tokens_to_ids("<|im_end|>")}


def test_a_template_that_ends_a_final_and_an_earlier_answer_differently_gives_both(tokenizer, monkeypatch):
    """OLMo 3's template (read with its tokenizer on 2026-12-07): '...assistant\\nKay Moss<|endoftext|>' when the
    answer is the last message, '...Kay Moss<|im_end|>\\n<|im_start|>user...' when another turn follows. Both end a
    continuation; the forward score ends with the final one."""
    def olmo_like(tok, messages, add_generation_prompt):
        end = "<|endoftext|>" if messages[-1]["role"] == "assistant" else "<|im_end|>\n<|im_start|>user\nThank you.<|im_end|>\n"
        return "<|im_start|>assistant\n" + model_profile.MARKER + end
    monkeypatch.setattr(model_profile, "render_chat", olmo_like)
    ids = {tokenizer.convert_tokens_to_ids(t) for t in ("<|endoftext|>", "<|im_end|>")}
    assert turn_end_ids(tokenizer) == ids
    assert turn_end_id(tokenizer) == tokenizer.convert_tokens_to_ids("<|endoftext|>")
