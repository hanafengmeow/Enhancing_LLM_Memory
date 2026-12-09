"""The decoding rules every step of starts_choice that generates shares (the answer step's continuations and the
choose step's written answers; code review of 2026-12-09: the choose step generated with the model's own
generation_config, so Qwen2.5-72B's repetition_penalty 1.05 was applied to its list choice, and it stopped only at the
generation_config's stop tokens). Each rule is read from the model's own tokenizer and chat template, so no code here
names a model's tokens.

    special_ids               the tokenizer's control tokens, never an answer start (answer.generate.answer_starts)
    turn_end_id               the token the chat template writes after an answer (answer.scores; choose.readout's ``end``)
    turn_end_ids              every token the template writes after an answer, final or not: each ends a generation
                              (OLMo ends a final answer with <|endoftext|>, an earlier one with <|im_end|>, and only the
                              first is in its generation_config)
    GREEDY                    the decoding arguments of every generation, whatever the model's generation_config holds

For the Qwen models each rule gives <|im_end|> and plain greedy decoding (tests/common/test_decoding.py).
"""

from __future__ import annotations

from shared_core.authorship.questions.open import open_messages
from shared_core.llm.batching import token_ids
from shared_core.llm.chat import render_chat

GREEDY = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None,
          "repetition_penalty": 1.0}     # Qwen2.5-Instruct's generation_config sets 1.05, Qwen3-32B's none (code review P1, 2026-12-07)
MARKER = "Kay Moss; Lou Reed"            # an answer text to find in a rendered conversation


def special_ids(tokenizer) -> set[int]:
    """The tokenizer's special token ids: its named special tokens and every added token marked special. A start must
    be answer text, never such a control token (Gemma 4's thinking channel opener; none of the Qwen3-32B run's 291,456
    starts was one, 2026-12-07)."""
    added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    return set(tokenizer.all_special_ids) | {i for i, t in added.items() if getattr(t, "special", False)}


def _token_after_answer(tokenizer, more: list[dict]) -> int:
    """The first token the chat template writes after the answer MARKER, in the open question's conversation followed
    by ``more`` messages; it must be a special token, else refused."""
    messages = open_messages("A Title", 2000) + [{"role": "assistant", "content": MARKER}] + more
    text = render_chat(tokenizer, messages, add_generation_prompt=False)
    if MARKER not in text:
        raise ValueError("the chat template does not write an assistant answer as given")
    after = token_ids(tokenizer, text[text.rindex(MARKER) + len(MARKER):])
    if not after or after[0] not in special_ids(tokenizer):
        raise ValueError(f"the chat template writes no special token right after an answer: {after[:3]}")
    return after[0]


def turn_end_id(tokenizer) -> int:
    """The token the model's chat template writes right after the final assistant answer (Qwen: ``<|im_end|>``;
    Gemma 4: ``<turn|>``; OLMo 3: ``<|endoftext|>``): the token a forward score ends with."""
    return _token_after_answer(tokenizer, [])


def turn_end_ids(tokenizer) -> set[int]:
    """Every token the chat template writes right after an answer: after the final one (turn_end_id) and after one
    that another turn follows (OLMo 3: ``<|im_end|>``). Each ends a continuation, with the generation_config's."""
    return {turn_end_id(tokenizer), _token_after_answer(tokenizer, [{"role": "user", "content": "Thank you."}])}
