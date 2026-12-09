"""The read-out of a numbered question on the tiny random model: the digits' tokens, one position's read-out, the
written answer with the read-out of its first position, and the read-out of the position after a row."""

import pytest

torch = pytest.importorskip("torch")

from shared_core.llm.batching import token_ids                          # noqa: E402
from shared_core.prompt import open_prompt                              # noqa: E402

from starts_choice.answer.generate import continue_rows                 # noqa: E402
from starts_choice.choose import readout                                # noqa: E402
from starts_choice.choose.readout import digit_ids, next_tokens, read_out, word_ids, written_answers   # noqa: E402

TITLES = [("Student Team Learning", 1984), ("Attention Is All You Need", 2017),
          ("One-Dimensional Simulation of Clay Drying", 2000)]


@pytest.fixture
def prompts(tokenizer):
    return [open_prompt(tokenizer, t, y) for t, y in TITLES]


VOCAB = ["<pad>", "9", "8", "<|im_end|>", "7", "6", "5", "4", "3", "2", "1", "0", " Lee"]      # a token's id is its place
END = VOCAB.index("<|im_end|>")                  # the end-of-turn token (a chat template's; this fake tokenizer has none)


class _Words:
    """A tokenizer of VOCAB; ``split`` names texts that are several tokens ({"7": 2}: the digit 7 is two tokens)."""

    def __init__(self, split=None):
        self.split = split or {}

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [VOCAB.index(text)] * self.split.get(text, 1)}

    def convert_tokens_to_ids(self, token):
        return VOCAB.index(token)

    def decode(self, ids):
        return "".join(VOCAB[i] for i in ids)


def test_each_digit_is_one_token_or_the_tokenizer_is_refused(tokenizer):
    ids = digit_ids(tokenizer)
    assert [tokenizer.decode([i]) for i in ids] == list("0123456789") and len(set(ids)) == 10
    assert digit_ids(_Words()) == [11, 10, 9, 8, 7, 6, 5, 4, 2, 1]                # the ids of 0, 1, ... 9, in that order
    with pytest.raises(ValueError, match="the digit '7' is 2 tokens in this tokenizer, not one"):
        digit_ids(_Words({"7": 2}))
    with pytest.raises(ValueError, match="the digit '0' is 0 tokens"):
        digit_ids(_Words({"0": 0}))


def test_read_out_of_one_position_on_crafted_log_probabilities():
    """The model is surest of "3" (id 8), then "1" (id 10), then the end of the turn (id 3), then " Lee" (id 12):
    ``digits`` are the log p of 0..9 in the digits' order, not in the order of the ids; ``end`` is the end-of-turn
    token's; ``top`` the most likely tokens, the most likely first, each with its id and text."""
    tok = _Words()
    logits = torch.full((len(VOCAB),), -3.0)
    logits[8], logits[10], logits[3], logits[12] = 4.0, 3.0, 2.0, 1.0
    logps = logits.log_softmax(-1)
    r = read_out(logps, tok, digit_ids(tok), 3, end_id=END)
    assert list(r) == ["digits", "end", "top"] and len(r["digits"]) == 10
    assert r["digits"] == [float(logps[i]) for i in (11, 10, 9, 8, 7, 6, 5, 4, 2, 1)]
    assert max(range(10), key=lambda d: r["digits"][d]) == 3 and r["digits"][1] == float(logps[10]) > r["digits"][0]
    assert r["end"] == float(logps[3])
    assert [(t["token_id"], t["text"]) for t in r["top"]] == [(8, "3"), (10, "1"), (3, "<|im_end|>")]
    assert [t["logp"] for t in r["top"]] == [pytest.approx(float(logps[i])) for i in (8, 10, 3)]
    assert sum(torch.tensor(r["digits"]).exp()) + torch.exp(torch.tensor(r["end"])) < 1               # raw: nothing renormalised
    assert [t["token_id"] for t in read_out(logps, tok, digit_ids(tok), 4, end_id=END)["top"]] == [8, 10, 3, 12]
    for bad in (float("-inf"), float("nan"), float("inf")):
        broken = logps.clone()
        broken[0] = bad                                                           # one token, not even a digit
        with pytest.raises(ValueError, match="non-finite log probabilities at a read-out position"):
            read_out(broken, tok, digit_ids(tok), 3, end_id=END)


def _alone(tiny_model, row):
    """The log probabilities of the position after ``row``, the row run alone (no batch, no padding)."""
    with torch.no_grad():
        return tiny_model(input_ids=torch.tensor([row])).logits[0, -1].float().log_softmax(-1)


def _close(a: dict, b: dict) -> bool:
    """Two read-outs agree within 1e-4, with the same top tokens in the same order."""
    values = lambda r: r["digits"] + [r["end"]] + [t["logp"] for t in r["top"]]          # noqa: E731
    return [t["token_id"] for t in a["top"]] == [t["token_id"] for t in b["top"]] and \
        max(abs(x - y) for x, y in zip(values(a), values(b))) < 1e-4


def test_written_answers_come_with_the_read_out_of_their_first_position(tokenizer, tiny_model, prompts):
    rows = [token_ids(tokenizer, p) for p in prompts]                             # 3 lengths: two of them are padded
    got = written_answers(tiny_model, tokenizer, rows, 5, batch_size=2, top=5)
    greedy = continue_rows(tiny_model, tokenizer, rows, 5, batch_size=2)
    assert [(a.text, a.token_ids, a.finish_reason) for a, *_ in got] == [(g.text, g.token_ids, g.finish_reason) for g in greedy]
    digits, after = digit_ids(tokenizer), next_tokens(tiny_model, tokenizer, rows, batch_size=3, top=5)
    for row, (answer, first, _, _), again in zip(rows, got, after):
        assert 1 <= answer.n_tokens <= 5 and list(first) == ["digits", "end", "top"] and len(first["top"]) == 5
        assert first["top"][0]["token_id"] == answer.token_ids[0]              # the answer starts with its read-out's best token
        assert [t["logp"] for t in first["top"]] == sorted((t["logp"] for t in first["top"]), reverse=True)
        assert all(t["text"] == tokenizer.decode([t["token_id"]]) for t in first["top"])
        assert _close(first, again)                                               # the same position, another forward pass
        alone = _alone(tiny_model, row)
        assert [float(alone[d]) for d in digits] == pytest.approx(first["digits"], abs=1e-4)
        assert float(alone[tokenizer.convert_tokens_to_ids("<|im_end|>")]) == pytest.approx(first["end"], abs=1e-4)
    for batch_size in (1, 3):                                                  # another batching: the same answers and read-outs
        other = written_answers(tiny_model, tokenizer, rows, 5, batch_size=batch_size, top=5)
        assert [a.token_ids for a, *_ in other] == [a.token_ids for a, *_ in got]
        assert all(_close(o[1], g[1]) for o, g in zip(other, got))
    short = written_answers(tiny_model, tokenizer, rows, 2, batch_size=2, top=1)
    assert [s[0].token_ids for s in short] == [g[0].token_ids[:2] for g in got] and all(len(s[1]["top"]) == 1 for s in short)
    assert written_answers(tiny_model, tokenizer, [], 5, batch_size=2, top=5) == []


def test_next_tokens_read_the_position_after_each_row(tokenizer, tiny_model, prompts):
    """What the second digit of a number is read from: the prompt followed by the digit 1 is a row of its own, and its
    read-out is that of the position after the 1, not after the prompt."""
    rows = [token_ids(tokenizer, p) for p in prompts]
    one = digit_ids(tokenizer)[1]
    got = next_tokens(tiny_model, tokenizer, rows + [r + [one] for r in rows], batch_size=4, top=5)
    assert len(got) == 6
    for row, plain, after_one in zip(rows, got[:3], got[3:]):
        for r, want in ((plain, _alone(tiny_model, row)), (after_one, _alone(tiny_model, row + [one]))):
            assert [float(want[d]) for d in digit_ids(tokenizer)] == pytest.approx(r["digits"], abs=1e-4)
            assert r["top"][0]["token_id"] == int(want.argmax())
            assert r["top"][0]["logp"] == pytest.approx(float(want.max()), abs=1e-4)
        assert plain["digits"] != after_one["digits"]
    one_by_one = next_tokens(tiny_model, tokenizer, rows, batch_size=1, top=5)
    assert all(_close(a, b) for a, b in zip(one_by_one, got[:3])) and next_tokens(tiny_model, tokenizer, [], 4, 5) == []


def test_each_word_read_at_a_first_position_is_one_token_or_refused(tokenizer):
    """The names question reads "none" at the first position: one token in the Qwen3 tokenizer."""
    assert word_ids(tokenizer, ["none"]) == {"none": token_ids(tokenizer, "none")[0]} and word_ids(tokenizer, []) == {}
    assert word_ids(_Words(), [" Lee", "1"]) == {" Lee": 12, "1": 10}
    with pytest.raises(ValueError, match="the word ' Lee' is 2 tokens in this tokenizer, not one"):
        word_ids(_Words({" Lee": 2}), [" Lee"])


def test_read_out_adds_the_words_log_probabilities_only_when_words_are_given():
    tok = _Words()
    logps = torch.arange(len(VOCAB), dtype=torch.float).log_softmax(-1)
    plain = read_out(logps, tok, digit_ids(tok), 3, end_id=END)
    assert list(plain) == ["digits", "end", "top"] and read_out(logps, tok, digit_ids(tok), 3, {}, end_id=END) == plain
    r = read_out(logps, tok, digit_ids(tok), 3, {" Lee": 12, "1": 10}, end_id=END)
    assert list(r) == ["digits", "end", "top", "words"] and {k: r[k] for k in plain} == plain
    assert r["words"] == {" Lee": float(logps[12]), "1": float(logps[10])} and r["words"]["1"] == r["digits"][1]


def test_written_answers_come_with_the_log_probability_of_each_token_written(tokenizer, tiny_model, prompts):
    """``token_logps[t]`` is the log p of the answer's token t at its place: the same number as a forward pass over the
    prompt followed by the answer's first t tokens, run alone. ``end_logp`` is the end token's after the whole answer
    (None when the answer was cut). The first token's is the best token's of the first read-out."""
    rows = [token_ids(tokenizer, p) for p in prompts]
    got = written_answers(tiny_model, tokenizer, rows, 5, batch_size=2, top=5, words=word_ids(tokenizer, ["none"]))
    assert any(a.n_tokens >= 2 for a, *_ in got)                                 # else the loop below checks one position only
    for row, (answer, first, logps, end) in zip(rows, got):
        assert len(logps) == answer.n_tokens and all(v <= 0 for v in logps)
        for t, token in enumerate(answer.token_ids):
            assert float(_alone(tiny_model, row + answer.token_ids[:t])[token]) == pytest.approx(logps[t], abs=1e-4)
        assert logps[0] == pytest.approx(first["top"][0]["logp"], abs=1e-5)
        assert (end is None) == (answer.finish_reason == "length")
        if end is not None:
            assert float(_alone(tiny_model, row + answer.token_ids)[answer.stop_token_id]) == pytest.approx(end, abs=1e-4)
        assert first["words"] == {"none": pytest.approx(float(_alone(tiny_model, row)[token_ids(tokenizer, "none")[0]]), abs=1e-4)}
    plain = written_answers(tiny_model, tokenizer, rows, 5, batch_size=2, top=5)
    assert all("words" not in p[1] and p[2] == pytest.approx(g[2], abs=1e-5) for p, g in zip(plain, got))


def test_top_none_reads_no_position_and_writes_the_same_answers(tokenizer, tiny_model, prompts):
    """The names question (the user, 2026-12-09) has no number to read: ``top`` None gives the same answers, tokens and
    log probabilities with no read-out (None in its place); words cannot be read at a position that is not read."""
    rows = [token_ids(tokenizer, p) for p in prompts]
    read = written_answers(tiny_model, tokenizer, rows, 5, batch_size=2, top=5)
    plain = written_answers(tiny_model, tokenizer, rows, 5, batch_size=2, top=None)
    for (a, first, logps, end), (b, none, logps_b, end_b) in zip(read, plain):
        assert first is not None and none is None
        assert (a.text, a.token_ids, a.finish_reason) == (b.text, b.token_ids, b.finish_reason)
        assert logps == pytest.approx(logps_b, abs=1e-6) and (end is None) == (end_b is None)
    with pytest.raises(ValueError, match="top None does not read"):
        written_answers(tiny_model, tokenizer, rows, 5, batch_size=2, top=None, words=word_ids(tokenizer, ["none"]))


class _NaNAfterFirst:
    """The tiny model, whose generate() returns NaN logits from the second step on (a broken card or model)."""

    def __init__(self, model):
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)

    def generate(self, **kw):
        out = self._model.generate(**kw)
        out.logits = (out.logits[0], *(torch.full_like(x, float("nan")) for x in out.logits[1:]))
        return out


def test_non_finite_log_probabilities_of_written_tokens_are_refused(tokenizer, tiny_model, prompts):
    """A NaN log p is never stored: the answer's rows stop the run (the numbered question's read-out refused NaN at its
    positions already; the names question reads no position, so the written tokens are checked)."""
    rows = [token_ids(tokenizer, p) for p in prompts]
    assert written_answers(tiny_model, tokenizer, rows, 3, batch_size=3, top=None)               # the plain model passes
    with pytest.raises(ValueError, match="non-finite log probabilities of written tokens"):
        written_answers(_NaNAfterFirst(tiny_model), tokenizer, rows, 3, batch_size=3, top=None)


def test_the_end_read_out_is_the_chat_templates_end_token(tokenizer):
    """``end`` is the log p of the token the model's chat template writes after an answer (common.decoding.turn_end_id),
    not a fixed token: for Qwen <|im_end|>."""
    logps = torch.randn(len(tokenizer)).log_softmax(-1)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert read_out(logps, tokenizer, digit_ids(tokenizer), 3)["end"] == pytest.approx(float(logps[end]))


def _argmax_answer(model, row, n, stops):
    """The plain most likely continuation of one row, a token at a time, no cache: the reference greedy answer."""
    ids, out = list(row), []
    with torch.no_grad():
        for _ in range(n):
            t = int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax())
            if t in stops:
                break
            out.append(t)
            ids.append(t)
    return out


def test_written_answers_ignore_a_repetition_penalty_in_the_generation_config(tokenizer, tiny_model, prompts):
    """Qwen2.5-Instruct's generation_config holds repetition_penalty 1.05, which also lowers the option numbers already
    in the prompt (code review, 2026-12-09): the written answer stays the plain most likely one. A copy of the tiny model
    gets a strong penalty; the default generate() call on it does change the text, written_answers does not."""
    import copy
    from shared_core.llm.generation import stop_token_ids
    model = copy.deepcopy(tiny_model)
    model.generation_config.repetition_penalty = 5.0
    stops = stop_token_ids(model, tokenizer)
    rows = [token_ids(tokenizer, p) for p in prompts]
    ours = written_answers(model, tokenizer, rows, 60, batch_size=1, top=None)
    plain = [_argmax_answer(model, r, 60, stops) for r in rows]
    assert [a.token_ids for a, *_ in ours] == plain
    penalised = [model.generate(input_ids=torch.tensor([r]), max_new_tokens=60, do_sample=False, temperature=None, top_p=None,
                                top_k=None, eos_token_id=sorted(stops))[0, len(r):].tolist() for r in rows]
    assert any(p[:len(q)] != q for p, q in zip(penalised, plain))      # the penalty would have changed the text


def test_a_written_answer_ends_at_any_token_the_template_writes_after_an_answer(tokenizer, tiny_model, prompts, monkeypatch):
    """A token of common.decoding.turn_end_ids that the generation_config does not list (OLMo 3's <|im_end|>) ends a
    written answer like a stop token: here the third token of the plain answer is declared such a token."""
    from shared_core.llm.generation import stop_token_ids
    rows = [token_ids(tokenizer, prompts[0])]
    plain = written_answers(tiny_model, tokenizer, rows, 8, batch_size=1, top=None)[0][0]
    third = plain.token_ids[2]
    assert third not in stop_token_ids(tiny_model, tokenizer)
    monkeypatch.setattr(readout, "turn_end_ids", lambda tok: {third})
    cut = written_answers(tiny_model, tokenizer, rows, 8, batch_size=1, top=None)[0][0]
    assert cut.token_ids == plain.token_ids[:plain.token_ids.index(third)] and cut.finish_reason == "stop"
