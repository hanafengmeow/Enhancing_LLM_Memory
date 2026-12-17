"""recognition/comparative.py, scheme B's greedy window generation (design 6.1, 10) on the tiny random Qwen3 (CPU):
each row is cut at its own budget whatever the batch, a budget hit before the stop token is "length" (the stop token
counts in the budget and is not kept), the caller's stop ids are used, and a prompt plus budget over the model's
context is refused before inference. The parser, budget and vote tests are in test_comparative.py."""

import math

import pytest

from shared_core.llm.batching import token_ids
from shared_core.recognition.comparative import parse_reply

NO = "NO_MATCH"
NAMES = ["Bob Kay", "Ann Lee", "C. Dee", "A. Lee"]


def _prompts(tokenizer):
    from shared_core.llm.chat import render_chat
    users = ["Pick: Ann Lee; Bob Kay", "Who?", "Select all authors of 'A Much Longer Title With Many Words' from: "
             "C. Dee; A. Lee; Bob Kay", "Pick one: Paris, Lyon"]
    return [render_chat(tokenizer, [{"role": "user", "content": u}]) for u in users]


def _same(a, b):
    assert [r["token_ids"] for r in a] == [r["token_ids"] for r in b]
    assert [(r["text"], r["finish_reason"], r["budget"]) for r in a] == [(r["text"], r["finish_reason"], r["budget"])
                                                                          for r in b]
    for x, y in zip(a, b):
        assert x["token_logps"] == pytest.approx(y["token_logps"], abs=1e-4)


def test_generate_windows_cuts_each_row_at_its_own_budget_whatever_the_batch(tiny_model, tokenizer):
    from shared_core.llm.generation import stop_token_ids
    from shared_core.recognition.comparative import generate_windows
    prompts, budgets, stops = _prompts(tokenizer), [4, 2, 6, 3], stop_token_ids(tiny_model, tokenizer)
    one = generate_windows(tiny_model, tokenizer, prompts, budgets, 1, stops)
    _same(one, generate_windows(tiny_model, tokenizer, prompts, budgets, 2, stops))
    _same(one, generate_windows(tiny_model, tokenizer, prompts, budgets, 4, stops))
    for r, b in zip(one, budgets):
        assert r["budget"] == b and len(r["token_ids"]) == len(r["token_logps"]) <= b
        assert r["finish_reason"] in ("stop", "length")
        assert (r["finish_reason"] == "length") == (len(r["token_ids"]) == b)
        assert r["text"] == tokenizer.decode(r["token_ids"])
        assert all(math.isfinite(x) and x <= 0 for x in r["token_logps"])
    longer = generate_windows(tiny_model, tokenizer, [prompts[1]], [6], 1, stops)[0]
    if one[1]["finish_reason"] == "length":                          # the short budget's tokens are the long one's start
        assert longer["token_ids"][:2] == one[1]["token_ids"]
    assert generate_windows(tiny_model, tokenizer, [], [], 2, stops) == []


def _force(model, tokenizer, rule):
    """Make the tiny model's next token a function of its last input token (per row), via two hooks."""
    import torch
    last = {}

    def pre(module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        last["ids"] = ids[:, -1].tolist()

    def post(module, args, logits):
        bump = torch.zeros_like(logits)
        for row, prev in enumerate(last["ids"]):
            bump[row, :, rule(prev)] = 1e4
        return logits + bump
    return [model.register_forward_pre_hook(pre, with_kwargs=True), model.lm_head.register_forward_hook(post)]


def test_a_budget_hit_before_the_stop_token_is_length(tiny_model, tokenizer):
    """The forced reply is two tokens then the stop token: a budget of 2 is cut ("length"), a budget of 3 or more
    has room for the stop token ("stop", the same two tokens); the stop token is not part of the reply."""
    from shared_core.recognition.comparative import generate_windows
    a, b = token_ids(tokenizer, " alpha")[0], token_ids(tokenizer, " beta")[0]
    stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
    hooks = _force(tiny_model, tokenizer, lambda prev: b if prev == a else (stop if prev == b else a))
    try:
        got = generate_windows(tiny_model, tokenizer, _prompts(tokenizer)[:3], [2, 5, 3], 3, {stop})
        only_a = generate_windows(tiny_model, tokenizer, _prompts(tokenizer)[:1], [5], 1, {a})
    finally:
        for h in hooks:
            h.remove()
    assert [(r["token_ids"], r["finish_reason"]) for r in got] == [([a, b], "length"), ([a, b], "stop"),
                                                                    ([a, b], "stop")]
    assert all(len(r["token_logps"]) == 2 for r in got)
    assert only_a[0]["token_ids"] == [] and only_a[0]["finish_reason"] == "stop"   # the caller's stop ids are used
    assert only_a[0]["text"] == ""
    assert parse_reply(only_a[0]["text"], only_a[0]["finish_reason"], NAMES, "multi", NO)["status"] == "empty"


def test_context_overflow_is_refused_before_inference(tiny_model, tokenizer):
    from shared_core.recognition.comparative import generate_windows
    prompts = _prompts(tokenizer)[:2]
    room = tiny_model.config.max_position_embeddings - len(token_ids(tokenizer, prompts[0]))
    with pytest.raises(ValueError):
        generate_windows(tiny_model, tokenizer, prompts, [room + 1, 3], 2, {tokenizer.eos_token_id})


def test_generate_windows_refuses_mismatched_or_bad_budgets(tiny_model, tokenizer):
    from shared_core.recognition.comparative import generate_windows
    prompts = _prompts(tokenizer)[:2]
    with pytest.raises(ValueError):
        generate_windows(tiny_model, tokenizer, prompts, [3], 2, {tokenizer.eos_token_id})
    with pytest.raises(ValueError):
        generate_windows(tiny_model, tokenizer, prompts, [3, 0], 2, {tokenizer.eos_token_id})


def test_the_model_generation_config_repetition_penalty_is_not_inherited(tiny_model, tokenizer, monkeypatch):
    """Qwen2.5-72B-Instruct's generation config sets repetition_penalty 1.05: replies must stay plain greedy. Forced
    logits: X (a prompt token) 1.0, Y (not in the prompt) 0.98, all else 0; a 1.05 penalty would lower X to 0.952 and
    pick Y."""
    import torch
    from shared_core.recognition.comparative import generate_windows
    prompt = _prompts(tokenizer)[0]
    x, y = token_ids(tokenizer, " Kay")[0], token_ids(tokenizer, " zebra")[0]
    assert x in token_ids(tokenizer, prompt) and y not in token_ids(tokenizer, prompt)

    def post(module, args, logits):
        out = torch.zeros_like(logits)
        out[..., x], out[..., y] = 1.0, 0.98
        return out
    monkeypatch.setattr(tiny_model.generation_config, "repetition_penalty", 1.05)
    hook = tiny_model.lm_head.register_forward_hook(post)
    try:
        got = generate_windows(tiny_model, tokenizer, [prompt], [1], 1, {tokenizer.eos_token_id})[0]
    finally:
        hook.remove()
    assert got["token_ids"] == [x] and got["finish_reason"] == "length"


def test_no_batch_is_wider_than_the_context(tiny_model, tokenizer, monkeypatch):
    """A left-padded batch is as wide as its longest prompt plus its largest budget. Two rows that each fit the
    context alone (a long prompt with a short budget, a short prompt with a long one) must not share a batch whose
    width exceeds it; the replies equal those of batch size 1."""
    from shared_core.recognition.comparative import generate_windows
    prompts = _prompts(tokenizer)
    long_p, short_p = prompts[2], prompts[1]
    n_long, n_short = len(token_ids(tokenizer, long_p)), len(token_ids(tokenizer, short_p))
    context = n_long + 2
    budgets = [2, context - n_short]                         # each row fits alone, exactly or with room
    assert n_long + max(budgets) > context                   # the naive batch of both would not
    monkeypatch.setattr(tiny_model.config, "max_position_embeddings", context)
    stops = {tokenizer.eos_token_id}
    widths, real = [], tiny_model.generate

    def spy(*args, **kwargs):
        widths.append(kwargs["input_ids"].shape[1] + kwargs["max_new_tokens"])
        return real(*args, **kwargs)
    monkeypatch.setattr(tiny_model, "generate", spy)
    together = generate_windows(tiny_model, tokenizer, [long_p, short_p], budgets, 2, stops)
    assert widths and max(widths) <= context
    widths.clear()
    _same(together, generate_windows(tiny_model, tokenizer, [long_p, short_p], budgets, 1, stops))
    assert [r["budget"] for r in together] == budgets
    assert all(len(r["token_ids"]) <= b for r, b in zip(together, budgets))


class _NestedConfig:
    """Like Mistral3Config: no top-level max_position_embeddings, the text model's config holds it."""

    def __init__(self, context):
        self._text = None if context is None else type("TextConfig", (), {"max_position_embeddings": context})()

    def get_text_config(self, *args, **kwargs):
        return self._text if self._text is not None else type("TextConfig", (), {})()


def test_the_context_is_read_from_the_text_config_when_the_top_level_lacks_it(tiny_model, tokenizer, monkeypatch):
    from shared_core.recognition.comparative import generate_windows
    prompt = _prompts(tokenizer)[1]
    n = len(token_ids(tokenizer, prompt))
    monkeypatch.setattr(tiny_model, "config", _NestedConfig(n + 4))
    assert not hasattr(tiny_model.config, "max_position_embeddings")
    with pytest.raises(ValueError, match=f"context of {n + 4} tokens"):
        generate_windows(tiny_model, tokenizer, [prompt], [5], 1, {tokenizer.eos_token_id})


def test_a_model_without_any_context_length_is_refused(tiny_model, tokenizer, monkeypatch):
    from shared_core.recognition.comparative import generate_windows
    monkeypatch.setattr(tiny_model, "config", _NestedConfig(None))
    with pytest.raises(ValueError, match="max_position_embeddings"):
        generate_windows(tiny_model, tokenizer, _prompts(tokenizer)[:1], [5], 1, {tokenizer.eos_token_id})
