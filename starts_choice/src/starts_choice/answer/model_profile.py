"""Everything in the answer step that depends on which model runs, in one place (the user, 2026-12-07: "要单独抽出来
这样随时可以换不同的模型跑"). No code here or elsewhere in the step names a model's tokens: each rule is read from the
model's own tokenizer and chat template, so a model is added with one entry in core/config/models.yaml and one
experiment file (answer_starts_all_v3_<model>.yaml), with no code change.

    special_ids               the tokenizer's control tokens, never an answer start (generate.answer_starts)
    turn_end_id               the token the chat template writes after an answer, scored last (scores.forward_scores)
    turn_end_ids              every token the template writes after an answer, final or not: each ends a continuation
                              (generate.continue_rows; OLMo ends a final answer with <|endoftext|>, an earlier one with
                              <|im_end|>, and only the first is in its generation_config)
    GREEDY                    the decoding arguments of a continuation, whatever the model's generation_config holds
                              (generate.continue_rows)
    asks_stored_question      whether the input rows' stored question is this model's (pipeline.run_answer)
    has_stored_samples        whether the ordinary pool (the stored samples) is this model's (pipeline.load_experiment)

For Qwen3-32B every rule gives what the step did before (tests/answer/test_model_profile.py).
"""

from __future__ import annotations

from shared_core.authorship.questions.open import open_messages
from shared_core.llm.batching import token_ids
from shared_core.llm.chat import render_chat

INPUTS_MODEL = "qwen3-32b"               # whose answers the input rows hold: the question, the greedy answer, the stored samples (manifest.csv)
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


def asks_stored_question(model: str) -> bool:
    """True for the model whose answers the input rows hold: its stored question must be the question asked here. Any
    other model is asked in its own chat template from a paper's title and year, and nothing stored is used."""
    return model == INPUTS_MODEL


def has_stored_samples(model: str) -> bool:
    """True for the model whose samples the input rows store (the ordinary pool IS those samples)."""
    return model == INPUTS_MODEL
