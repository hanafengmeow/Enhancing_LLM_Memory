"""decoding.py, the model code copied from starts_choice (answer/generate.py and model_profile.py at 832c6efd): its tests
copied with it (starts_choice/tests/answer/test_generate.py and test_model_profile.py), on popqa's open question
instead of the authorship one: greedy continuations equal the core's greedy decoding, the answer starts are the most
likely distinct first tokens, a continuation's log probabilities are the model's, and the model rules are read from
the chat template. The test of starts_choice's inputs model is left out (popqa has no stored answers)."""

import pytest

torch = pytest.importorskip("torch")

from shared_core.llm.batching import token_ids                          # noqa: E402
from shared_core.llm.generation import generate_batch, stop_token_ids   # noqa: E402
from popqa.common import decoding                                         # noqa: E402
from popqa.common.decoding import (GREEDY, MARKER, answer_starts, continue_rows, score_spans,  # noqa: E402
                                   special_ids, turn_end_id, turn_end_ids)
from popqa.common.prompt import open_prompt                                # noqa: E402

QUESTIONS = ["What is John Finlay's occupation?", "What is the capital of Tattnall County?", "Who was the director of Pilot?"]


@pytest.fixture
def prompts(tokenizer):
    return [open_prompt(tokenizer, q) for q in QUESTIONS]


def test_continue_rows_is_the_core_s_greedy_decoding(tokenizer, tiny_model, prompts):
    rows = [token_ids(tokenizer, p) for p in prompts]
    ours = continue_rows(tiny_model, tokenizer, rows, 6, batch_size=2)
    core = generate_batch(tiny_model, tokenizer, prompts, max_new_tokens=6, batch_size=2)
    assert [(g.text, g.token_ids, g.finish_reason) for g in ours] == [(g.text, g.token_ids, g.finish_reason) for g in core]
    assert all(g.n_tokens <= 6 for g in ours)


def _argmax_continuation(model, row, n, stops):
    """Plain greedy, one row, no padding: the most likely next token, n times or until a stop token."""
    ids, out = list(row), []
    for _ in range(n):
        with torch.no_grad():
            t = int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax())
        if t in stops:
            break
        out.append(t)
        ids.append(t)
    return out


def test_continue_rows_ignores_a_repetition_penalty_in_the_generation_config(tokenizer, tiny_model, prompts):
    """Qwen2.5-Instruct's generation_config holds repetition_penalty 1.05 (code review P1, 2026-12-07): the
    continuation stays the plain most likely one. A copy of the tiny model gets a strong penalty; the default
    generate() call on it does change the text, continue_rows does not."""
    import copy
    model = copy.deepcopy(tiny_model)
    model.generation_config.repetition_penalty = 5.0
    stops = stop_token_ids(model, tokenizer)
    rows = [token_ids(tokenizer, p) for p in prompts]
    ours = continue_rows(model, tokenizer, rows, 60, batch_size=1)          # 60 tokens: long enough for the penalty to bite
    plain = [_argmax_continuation(model, r, 60, stops) for r in rows]
    assert [g.token_ids for g in ours] == plain
    penalised = [model.generate(input_ids=torch.tensor([r]), max_new_tokens=60, do_sample=False, temperature=None, top_p=None,
                                top_k=None, eos_token_id=sorted(stops))[0, len(r):].tolist() for r in rows]
    assert any(p[:len(q)] != q for p, q in zip(penalised, plain))      # the penalty would have changed the text


def test_a_continuation_ends_at_any_token_the_template_writes_after_an_answer(tokenizer, tiny_model, prompts, monkeypatch):
    """A token of model_profile.turn_end_ids that the generation_config does not list (OLMo 3's <|im_end|>) ends a
    continuation like a stop token: here the third token of the plain continuation is declared such a token."""
    rows = [token_ids(tokenizer, prompts[0])]
    plain = continue_rows(tiny_model, tokenizer, rows, 8, batch_size=1)[0]
    third = plain.token_ids[2]
    assert third not in stop_token_ids(tiny_model, tokenizer)
    monkeypatch.setattr(decoding, "turn_end_ids", lambda tok: {third})
    cut = continue_rows(tiny_model, tokenizer, rows, 8, batch_size=1)[0]
    assert cut.token_ids == plain.token_ids[:plain.token_ids.index(third)] and cut.finish_reason == "stop"


def test_answer_starts_are_the_most_likely_distinct_first_tokens(tokenizer, tiny_model, prompts):
    rows = [token_ids(tokenizer, p) for p in prompts]
    starts = answer_starts(tiny_model, tokenizer, rows, 5, batch_size=2)
    stops = stop_token_ids(tiny_model, tokenizer)
    assert [len(s) for s in starts] == [5, 5, 5]
    for row, chosen in zip(rows, starts):
        with torch.no_grad():
            logps = tiny_model(input_ids=torch.tensor([row])).logits[0, -1].float().log_softmax(-1)  # the row alone, no padding
        assert [s["logp"] for s in chosen] == sorted((s["logp"] for s in chosen), reverse=True)
        assert [s["rank"] for s in chosen] == sorted(s["rank"] for s in chosen) and chosen[0]["rank"] >= 1
        keys = [s["text"].strip().lower() for s in chosen]
        assert all(keys) and len(set(keys)) == 5 and not {s["token_id"] for s in chosen} & stops
        for s in chosen:
            assert s["text"] == tokenizer.decode([s["token_id"]]) and abs(s["logp"] - float(logps[s["token_id"]])) < 1e-4
        better = [t for t in torch.argsort(logps, descending=True).tolist()[:chosen[-1]["rank"]]]
        skipped = [t for t in better if t not in {s["token_id"] for s in chosen}]
        assert all(t in stops or not tokenizer.decode([t]).strip() or tokenizer.decode([t]).strip().lower() in keys for t in skipped)


def test_score_spans_reads_the_log_probability_of_every_target_token(tokenizer, tiny_model, prompts):
    rows = [token_ids(tokenizer, p) for p in prompts]
    targets = [token_ids(tokenizer, t) for t in ("Ann Lee; Bo Park", "Eve Stone", "R. Slavin; N. Madden; R. Stevens")]
    spans = [(f"s{i}", r, t) for i, (r, t) in enumerate(zip(rows, targets))]
    got = score_spans(tiny_model, tokenizer, spans, batch_size=2)
    assert [len(g) for g in got] == [len(t) for t in targets]
    for (_, prefix, target), logps in zip(spans, got):
        with torch.no_grad():
            alone = tiny_model(input_ids=torch.tensor([prefix + target])).logits[0].float().log_softmax(-1)
        want = [float(alone[len(prefix) - 1 + j, t]) for j, t in enumerate(target)]
        assert max(abs(a - b) for a, b in zip(logps, want)) < 1e-4
    one_batch = score_spans(tiny_model, tokenizer, spans, batch_size=3)             # another batching: the same scores
    assert [x for g in one_batch for x in g] == pytest.approx([x for g in got for x in g], abs=1e-4)


def test_the_end_position_reads_the_summed_probability_of_every_end_token(tokenizer, tiny_model, prompts):
    """With two end tokens (OLMo 3: <|endoftext|> and <|im_end|>; code review P2, 2026-12-07) the last target position
    is log(p(a) + p(b)); with one, its own log p, the same number as without end_ids."""
    q = token_ids(tokenizer, prompts[0])
    a, b = tokenizer.convert_tokens_to_ids("<|endoftext|>"), tokenizer.convert_tokens_to_ids("<|im_end|>")
    span = [("x", q, token_ids(tokenizer, "Ann Lee") + [a])]
    plain = score_spans(tiny_model, tokenizer, span, batch_size=1)[0]
    with torch.no_grad():
        last = tiny_model(input_ids=torch.tensor([q + span[0][2]])).logits[0, -2].float().log_softmax(-1)
    both = score_spans(tiny_model, tokenizer, span, batch_size=1, end_ids={a, b})[0]
    assert both[:-1] == plain[:-1] and both[-1] == pytest.approx(float(torch.logsumexp(last[[a, b]], -1)), abs=1e-4)
    assert both[-1] > plain[-1]
    assert score_spans(tiny_model, tokenizer, span, batch_size=1, end_ids={a})[0] == plain


def test_score_spans_refuses_an_empty_side_and_a_model_in_training(tokenizer, tiny_model, prompts):
    row = token_ids(tokenizer, prompts[0])
    with pytest.raises(ValueError, match="at least one token"):
        score_spans(tiny_model, tokenizer, [("s", row, [])], batch_size=2)
    with pytest.raises(ValueError, match="at least one token"):
        score_spans(tiny_model, tokenizer, [("s", [], row)], batch_size=2)
    with pytest.raises(ValueError, match="exceed context limit"):
        score_spans(tiny_model, tokenizer, [("s", row, row * (2048 // len(row) + 1))], batch_size=2)   # past the 2,048 positions
    tiny_model.train()
    try:
        with pytest.raises(ValueError, match="model.eval"):
            score_spans(tiny_model, tokenizer, [("s", row, row)], batch_size=2)
    finally:
        tiny_model.eval()


# ── the start-selection rule, on crafted logits (no real model: its top tokens never collide) ────────────────────────

TEXTS = ["<pad>", "Smith", "<|im_end|>", "  ", " smith", " Jones", "\n", "Lee", "<|endoftext|>", "SMITH ", "jones", "Lee ", "lee"]
ORDER_A = [2, 3, 1, 4, 8, 5, 6, 9, 11, 7, 12, 10, 0]      # token ids from the most to the least likely after prompt A
ORDER_B = [7, 12, 11, 6, 5, 2, 1, 4, 9, 10, 3, 8, 0]      # ... after prompt B


class _Tokenizer:
    pad_token_id, eos_token_id = 0, 2                      # <|im_end|> ends an answer
    all_special_ids = []                                   # none declared: the order rule alone (special tokens: the test below)

    def decode(self, ids):
        return "".join(TEXTS[i] for i in ids)


class _Model:
    """Next-token logits read from a table by the prompt's last token: prompt A ends in token 1, prompt B in token 7."""
    generation_config = type("G", (), {"eos_token_id": [2, 8]})        # <|endoftext|> is a stop token by the model's config only

    def __init__(self):
        self.weight = torch.zeros(1)
        self.table = torch.zeros(len(TEXTS), len(TEXTS))
        for last, order in ((1, ORDER_A), (7, ORDER_B)):
            for place, token in enumerate(order):
                self.table[last, token] = -0.5 * place

    def get_input_embeddings(self):
        return self

    def __call__(self, input_ids, attention_mask, position_ids, use_cache, logits_to_keep):
        assert logits_to_keep == 1 and attention_mask[:, -1].all()       # left-padded: the last column is each prompt's last token
        return type("Out", (), {"logits": self.table[input_ids[:, -1]][:, None, :]})


def test_the_start_rule_on_crafted_logits():
    """The decided rule: the k most likely first tokens that differ as text after strip + lower case, stop tokens and
    white-space-only tokens left out; rank = the place in the whole vocabulary, from 1.

    Prompt A, by probability: <|im_end|> (stop), "  " (white space), "Smith" (1st start, rank 3), " smith" (the same
    start), <|endoftext|> (stop), " Jones" (2nd, rank 6), a newline (white space), "SMITH " (the same as Smith),
    "Lee " (3rd, rank 9), "Lee" and "lee" (the same as "Lee "), "jones" (the same as " Jones"), "<pad>" (4th, rank 13).
    Prompt B: "Lee" (rank 1), then "lee" (differs only by case) and "Lee " (differs only by a space) are the same start."""
    model, tok = _Model(), _Tokenizer()
    a, b = answer_starts(model, tok, [[5, 1], [7]], 4, batch_size=2)          # B is shorter: padded on the left
    assert [(s["token_id"], s["text"], s["rank"]) for s in a] == [(1, "Smith", 3), (5, " Jones", 6), (11, "Lee ", 9), (0, "<pad>", 13)]
    assert [(s["token_id"], s["text"], s["rank"]) for s in b] == [(7, "Lee", 1), (5, " Jones", 5), (1, "Smith", 7), (0, "<pad>", 13)]
    for chosen, last in ((a, 1), (b, 7)):
        logps = model.table[last].log_softmax(-1)
        assert [s["logp"] for s in chosen] == [float(logps[s["token_id"]]) for s in chosen]
        assert [s["logp"] for s in chosen] == sorted((s["logp"] for s in chosen), reverse=True)
    assert answer_starts(model, tok, [[5, 1], [7]], 4, batch_size=1) == [a, b]                       # one prompt a batch: the same
    assert answer_starts(model, tok, [[5, 1]], 2, batch_size=2) == [a[:2]]                           # a smaller k: the first of them
    assert [len(s) for s in answer_starts(model, tok, [[5, 1], [7]], 20, batch_size=2)] == [4, 4]    # only 4 distinct starts exist


def test_a_special_token_is_never_a_start():
    """A start must be answer text (2026-12-07, for Gemma 4's control tokens): a token the tokenizer marks special is left
    out like a stop token. Prompt A's 4th start was "<pad>" (rank 13); declared special, it is gone and A has 3 starts."""
    class Declared(_Tokenizer):
        all_special_ids = [0, 2]
    a, b = answer_starts(_Model(), Declared(), [[5, 1], [7]], 4, batch_size=2)
    assert [(s["token_id"], s["text"], s["rank"]) for s in a] == [(1, "Smith", 3), (5, " Jones", 6), (11, "Lee ", 9)]
    assert all(s["token_id"] != 0 for s in b) and len(b) == 3


# ── the model rules (model_profile.py's tests) ──────────────────────────────────────────────────────────────────────

def test_the_end_token_is_read_from_the_chat_template(tokenizer):
    """Qwen's template writes <|im_end|> after an answer: the token the Qwen3-32B runs scored, unchanged."""
    assert turn_end_id(tokenizer) == tokenizer.convert_tokens_to_ids("<|im_end|>")


def test_a_template_without_a_special_token_after_the_answer_is_refused(tokenizer, monkeypatch):
    monkeypatch.setattr(decoding, "render_chat",
                        lambda tok, messages, add_generation_prompt: "Q: x\nA: " + MARKER + "\nthanks")
    with pytest.raises(ValueError, match="no special token right after an answer"):
        turn_end_id(tokenizer)
    monkeypatch.setattr(decoding, "render_chat", lambda tok, messages, add_generation_prompt: "no answer here")
    with pytest.raises(ValueError, match="does not write an assistant answer"):
        turn_end_id(tokenizer)


def test_special_ids_are_the_named_and_the_added_special_tokens(tokenizer):
    ids = special_ids(tokenizer)
    assert {tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|im_start|>", "<|endoftext|>")} <= ids
    assert tokenizer("Smith", add_special_tokens=False)["input_ids"][0] not in ids


def test_greedy_is_plain_greedy():
    """No sampling and no repetition penalty, whatever a model's generation_config holds (code review P1, 2026-12-07)."""
    assert GREEDY == {"do_sample": False, "temperature": None, "top_p": None, "top_k": None, "repetition_penalty": 1.0}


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
        return "<|im_start|>assistant\n" + MARKER + end
    monkeypatch.setattr(decoding, "render_chat", olmo_like)
    ids = {tokenizer.convert_tokens_to_ids(t) for t in ("<|endoftext|>", "<|im_end|>")}
    assert turn_end_ids(tokenizer) == ids
    assert turn_end_id(tokenizer) == tokenizer.convert_tokens_to_ids("<|endoftext|>")


class _Mistral3LikeConfig:
    """The model's own config, except that max_position_embeddings is only in the text config (as Mistral3Config)."""

    def __init__(self, real, context):
        self._real, self._text = real, type("TextConfig", (), {"max_position_embeddings": context})()

    def get_text_config(self, *args, **kwargs):
        return self._text

    def __getattr__(self, name):
        if name == "max_position_embeddings":
            raise AttributeError(name)
        return getattr(self._real, name)


def test_score_spans_guards_the_context_of_a_text_config(tokenizer, tiny_model, prompts, monkeypatch):
    """Mistral-Small-3.2 (Mistral3) keeps the context under text_config: the guard reads it there, never skips."""
    row = token_ids(tokenizer, prompts[0])
    monkeypatch.setattr(tiny_model, "config", _Mistral3LikeConfig(tiny_model.config, len(row) + 2))
    assert not hasattr(tiny_model.config, "max_position_embeddings")
    with pytest.raises(ValueError, match="exceed context limit"):
        score_spans(tiny_model, tokenizer, [("s", row, row[:3])], batch_size=1)
