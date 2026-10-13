"""Wrap messages in the model's chat template, with thinking as set in config/models.yaml (off for every
model, exactly like the old team's stage 1)."""

from __future__ import annotations

from ..common.config import load_models


def thinking_of(hf_id: str | None) -> bool:
    """models.yaml -> ``thinking`` of the model with this Hugging Face id; False for any other model
    (for example the tiny test model)."""
    for spec in load_models().values():
        if spec.get("hf_id") == hf_id:
            return bool(spec.get("thinking", False))
    return False


def render_chat(tokenizer, messages: list[dict], add_generation_prompt: bool = True) -> str:
    """Wrap messages in the model's chat template (thinking as in models.yaml for this tokenizer's model).

    The returned string ends where the assistant's answer begins, so the next
    token the model produces is the first token of its answer (a letter for MC,
    the first name for the open question).
    """
    enable_thinking = thinking_of(getattr(tokenizer, "name_or_path", None))
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:  # tokenizer without the enable_thinking kwarg
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt,
        )
