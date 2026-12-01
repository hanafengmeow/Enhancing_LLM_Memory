"""The read-out of a numbered question on the tiny random model: the digits' tokens, one position's read-out, the
written answer with the read-out of its first position, and the read-out of the position after a row."""

import pytest

torch = pytest.importorskip("torch")

from shared_core.llm.batching import token_ids                          # noqa: E402
from shared_core.prompt import open_prompt                              # noqa: E402

from starts_choice.answer.generate import continue_rows                 # noqa: E402
from starts_choice.choose.readout import digit_ids, next_tokens, read_out, written_answers   # noqa: E402

TITLES = [("Student Team Learning", 1984), ("Attention Is All You Need", 2017),
          ("One-Dimensional Simulation of Clay Drying", 2000)]


@pytest.fixture
def prompts(tokenizer):
    return [open_prompt(tokenizer, t, y) for t, y in TITLES]


VOCAB = ["<pad>", "9", "8", "<|im_end|>", "7", "6", "5", "4", "3", "2", "1", "0", " Lee"]      # a token's id is its place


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
    r = read_out(logps, tok, digit_ids(tok), 3)
    assert list(r) == ["digits", "end", "top"] and len(r["digits"]) == 10
    assert r["digits"] == [float(logps[i]) for i in (11, 10, 9, 8, 7, 6, 5, 4, 2, 1)]
    assert max(range(10), key=lambda d: r["digits"][d]) == 3 and r["digits"][1] == float(logps[10]) > r["digits"][0]
    assert r["end"] == float(logps[3])
    assert [(t["token_id"], t["text"]) for t in r["top"]] == [(8, "3"), (10, "1"), (3, "<|im_end|>")]
    assert [t["logp"] for t in r["top"]] == [pytest.approx(float(logps[i])) for i in (8, 10, 3)]
    assert sum(torch.tensor(r["digits"]).exp()) + torch.exp(torch.tensor(r["end"])) < 1               # raw: nothing renormalised
    assert [t["token_id"] for t in read_out(logps, tok, digit_ids(tok), 4)["top"]] == [8, 10, 3, 12]
    for bad in (float("-inf"), float("nan"), float("inf")):
        broken = logps.clone()
        broken[0] = bad                                                           # one token, not even a digit
        with pytest.raises(ValueError, match="non-finite log probabilities at a read-out position"):
            read_out(broken, tok, digit_ids(tok), 3)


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
    assert [(a.text, a.token_ids, a.finish_reason) for a, _ in got] == [(g.text, g.token_ids, g.finish_reason) for g in greedy]
    digits, after = digit_ids(tokenizer), next_tokens(tiny_model, tokenizer, rows, batch_size=3, top=5)
    for row, (answer, first), again in zip(rows, got, after):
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
        assert [a.token_ids for a, _ in other] == [a.token_ids for a, _ in got]
        assert all(_close(r, first) for (_, r), (_, first) in zip(other, got))
    short = written_answers(tiny_model, tokenizer, rows, 2, batch_size=2, top=1)
    assert [a.token_ids for a, _ in short] == [a.token_ids[:2] for a, _ in got] and all(len(r["top"]) == 1 for _, r in short)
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
