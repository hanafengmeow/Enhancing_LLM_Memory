"""llm/generation.py: a left-padded batch equals the one-at-a-time runs (same token ids), the finish reason,
the stop token and the token count are read from the stop ids, generate itself stops at the stop ids even
when the generation config lacks <|im_end|>, and decode_rows (the decoding tail an experiment's sampling shares)
gives greedy decoding the answers it gave before it was split out. Tiny random model, CPU. (The comparison of the first-token logits
with the teacher-forced ones needs the candidate log p, left out of the copy.)"""

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from shared_core.llm.batching import TURN_END_TOKEN, pad_token_id  # noqa: E402
from shared_core.llm.batching import pad_rows, token_ids  # noqa: E402
from shared_core.llm.generation import (FINISH_REASONS, Generated, decode_rows, generate_batch, generate_greedy,  # noqa: E402
                                        split_at_stop, stop_token_ids)

HIDDEN = 32
LAYER = 1
MAX_NEW = 6


def test_batched_equals_one_at_a_time(tiny_model, tokenizer, prompts):
    batch = generate_batch(tiny_model, tokenizer, prompts, MAX_NEW)
    halves = generate_batch(tiny_model, tokenizer, prompts, MAX_NEW, batch_size=2)
    for p, b, h in zip(prompts, batch, halves):
        single = generate_batch(tiny_model, tokenizer, [p], MAX_NEW)[0]
        assert b.token_ids == h.token_ids == single.token_ids and 0 < b.n_tokens <= MAX_NEW
        assert b.text == single.text and b.finish_reason == single.finish_reason in FINISH_REASONS
    assert len({tuple(b.token_ids) for b in batch}) > 1                  # different prompts, different answers


def test_generate_greedy_is_deterministic_and_new_text_only(tiny_model, tokenizer, prompt):
    a = generate_greedy(tiny_model, tokenizer, prompt, MAX_NEW)
    b = generate_greedy(tiny_model, tokenizer, prompt, MAX_NEW)
    assert isinstance(a, str) and a == b
    assert "Now, answer the following question" not in a                 # the prompt is not echoed
    assert a == generate_batch(tiny_model, tokenizer, [prompt], MAX_NEW)[0].text


def test_finish_reason_and_token_count_come_from_the_stop_ids(tiny_model, tokenizer):
    stops = stop_token_ids(tiny_model, tokenizer)
    eos, pad = tokenizer.eos_token_id, pad_token_id(tokenizer)
    assert eos in stops and pad not in stops and pad != eos              # the pad after a finished row is not a stop
    assert split_at_stop([5, 6, eos, pad, pad], stops) == ([5, 6], "stop")
    assert split_at_stop([5, 6, 7], stops) == ([5, 6, 7], "length")
    assert split_at_stop([eos], stops) == ([], "stop")
    g = Generated(tokenizer.decode([5, 6]), [5, 6], "stop")
    assert g.n_tokens == 2 and g.stop_token_id is None                   # the stop token is optional for callers


def test_length_cut_is_reported(tiny_model, tokenizer, prompts):
    for g in generate_batch(tiny_model, tokenizer, prompts, 3):
        assert g.n_tokens <= 3 and (g.finish_reason == "length") == (g.n_tokens == 3)
        assert (g.stop_token_id is None) == (g.finish_reason == "length")


def test_generate_stops_at_im_end_even_when_the_generation_config_lacks_it(tiny_model, tokenizer, prompts, monkeypatch):
    """A generation config that lists only <|endoftext|> (as a base model's does): without the stop ids
    given to generate, every answer would run on to max_new_tokens before being cut at <|im_end|>."""
    im_end = tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)
    monkeypatch.setattr(tiny_model.generation_config, "eos_token_id", tokenizer.pad_token_id)   # <|endoftext|> only
    assert im_end == tokenizer.eos_token_id and im_end in stop_token_ids(tiny_model, tokenizer)  # the tokenizer adds it
    passes = []

    def always_end_the_turn(module, args, logits):           # the random model's next token is always <|im_end|>
        passes.append(logits.shape[1])
        bump = torch.zeros(logits.shape[-1], dtype=logits.dtype)
        bump[im_end] = 1e4
        return logits + bump

    handle = tiny_model.lm_head.register_forward_hook(always_end_the_turn)
    try:
        out = generate_batch(tiny_model, tokenizer, prompts, MAX_NEW)
    finally:
        handle.remove()
    assert [(g.text, g.n_tokens, g.finish_reason, g.stop_token_id) for g in out] == [("", 0, "stop", im_end)] * len(prompts)
    assert len(passes) == 1                                   # one forward pass: generate stopped, not MAX_NEW of them


def test_decode_rows_cuts_each_row_after_the_prompt_at_its_first_stop(tokenizer):
    eos, pad = tokenizer.eos_token_id, pad_token_id(tokenizer)
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")          # a special token that is no stop
    gen = torch.tensor([[pad, 11, 12, 5, im_start, 6, eos, pad],        # prompt width 3: left pad, two prompt tokens
                        [10, 11, 12, 7, 8, 9, 13, 14]])                 # no stop: cut by max_new_tokens
    got = decode_rows(gen, 3, tokenizer, {eos})
    assert [(g.token_ids, g.finish_reason, g.stop_token_id) for g in got] == [([5, im_start, 6], "stop", eos),
                                                                            ([7, 8, 9, 13, 14], "length", None)]
    assert got[0].text == tokenizer.decode([5, 6]) and "<|im_start|>" not in got[0].text   # special tokens left out


def test_greedy_answers_are_the_ones_of_the_inline_tail_decode_rows_replaced(tiny_model, tokenizer, prompts):
    """The loop _generate_rows held before decode_rows (2026-10-28), run on the same generate output, gives the same
    text, tokens, finish reason and stop token for every answer."""
    pad, stops = pad_token_id(tokenizer), stop_token_ids(tiny_model, tokenizer)
    rows = [token_ids(tokenizer, p) for p in prompts]
    input_ids, mask = pad_rows(rows, pad, "left", tiny_model.device)
    gen = tiny_model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=MAX_NEW, do_sample=False,
                              temperature=None, top_p=None, top_k=None, pad_token_id=pad, eos_token_id=sorted(stops))
    before = []
    for ids in gen[:, input_ids.shape[1]:].tolist():
        kept, why = split_at_stop(ids, stops)
        before.append(Generated(tokenizer.decode(kept, skip_special_tokens=True), kept, why,
                                ids[len(kept)] if why == "stop" else None))
    assert generate_batch(tiny_model, tokenizer, prompts, MAX_NEW, batch_size=len(prompts)) == before

