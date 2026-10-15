"""llm/generation.py: a left-padded batch equals the one-at-a-time runs (same token ids), the finish reason,
the stop token and the token count are read from the stop ids, generate itself stops at the stop ids even
when the generation config lacks <|im_end|>, and the first-token logits under p1_and_generated equal the
teacher-forced ones. Tiny random model, CPU."""

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from elm.llm.batching import TURN_END_TOKEN, assistant_starts, pad_token_id, token_ids  # noqa: E402
from elm.llm.generation import (  # noqa: E402
    FINISH_REASONS, Generated, generate_batch, generate_greedy, split_at_stop, stop_token_ids,
)
from elm.llm.hooks import Steer  # noqa: E402
from elm.llm.scoring import candidate_logprobs  # noqa: E402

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


def test_first_token_under_p1_and_generated_equals_teacher_forcing(tiny_model, tokenizer, prompts, vector):
    prompt = prompts[2]
    steer = Steer(LAYER, vector, 20.0, "p1_and_generated")
    rows = [token_ids(tokenizer, prompt)]
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad(), steer.hook(tiny_model, [len(rows[0])], assistant_starts(tokenizer, rows)):
        out = tiny_model.generate(**enc, max_new_tokens=1, do_sample=False, output_logits=True,
                                  return_dict_in_generate=True, pad_token_id=pad_token_id(tokenizer))
    gen_logp = torch.log_softmax(out.logits[0][0].float(), dim=-1)      # the first generated token's distribution
    score = candidate_logprobs(tiny_model, tokenizer, prompt, ["S. Wu; J. Park"], steer=steer)[0]
    assert score.token_logp[0] == pytest.approx(float(gen_logp[score.token_ids[0]]), abs=1e-4)
    plain = candidate_logprobs(tiny_model, tokenizer, prompt, ["S. Wu; J. Park"])[0]
    assert score.token_logp[0] != pytest.approx(plain.token_logp[0], abs=1e-3)   # the push reached P1
    first = generate_batch(tiny_model, tokenizer, [prompt], 1, steer=steer)[0]
    assert first.token_ids == [int(gen_logp.argmax())] or first.finish_reason == "stop"
