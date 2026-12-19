"""Unit and integration tests for format_changing.common.decoding."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from format_changing.common.decoding import (
    GREEDY, DecodedGeneration, StopStringCriteria, _input_device, cut_generation, encode_prompt,
    find_stop_string, generate_and_score, score_spans, special_ids, stop_token_ids_for,
    turn_end_id, turn_end_ids,
)
from shared_core.llm.chat import render_chat


class _StubModel:
    """Minimal CPU model stub for validating score_spans checks and logits_to_keep."""

    def __init__(self, *, vocab_size: int = 32, max_pos: int = 64, training: bool = False,
                 return_nan: bool = False):
        self.config = SimpleNamespace(max_position_embeddings=max_pos)
        self.generation_config = SimpleNamespace(eos_token_id=[2])
        self.device = torch.device("cpu")
        self.training = training
        self.vocab_size = vocab_size
        self.return_nan = return_nan
        self.calls: list[dict] = []

    def __call__(self, input_ids, attention_mask, position_ids, use_cache=False, logits_to_keep=None):
        self.calls.append({"shape": tuple(input_ids.shape), "use_cache": use_cache, "logits_to_keep": logits_to_keep})
        bsz, seqlen = input_ids.shape
        out_len = logits_to_keep if logits_to_keep is not None else seqlen
        logits = torch.zeros((bsz, out_len, self.vocab_size), dtype=torch.float32)
        if self.return_nan:
            logits[0, -2, 0] = float("nan")
        return SimpleNamespace(logits=logits)


class _GenStub(_StubModel):
    """Stub supporting canned generate() steps with StoppingCriteria checks."""

    def __init__(self, seqs):
        super().__init__(vocab_size=64, max_pos=64)
        self._seqs = seqs
        self.gen_kwargs = None
        self.generated_steps = 0

    def generate(self, **kwargs):
        self.gen_kwargs = kwargs
        cur = kwargs["input_ids"]
        crit = kwargs.get("stopping_criteria")
        for step in range(kwargs["max_new_tokens"]):
            nxt = torch.tensor([[s[step]] for s in self._seqs], dtype=torch.long)
            cur = torch.cat([cur, nxt], dim=1)
            self.generated_steps = step + 1
            if crit is not None and bool(crit(cur, None).all()):
                break
        return cur


def test_greedy_overrides_repetition_penalty():
    assert GREEDY == {"do_sample": False, "temperature": None, "top_p": None, "top_k": None, "repetition_penalty": 1.0}


def test_encode_prompt_bos_rules(mock_bos_tokenizer, mock_no_bos_tokenizer):
    chat_bos = render_chat(mock_bos_tokenizer, [{"role": "user", "content": "Hi"}])
    chat_bos_ids = encode_prompt(mock_bos_tokenizer, chat_bos, "chat")
    assert chat_bos_ids[:1] == [1] and chat_bos_ids[:2] != [1, 1]

    raw_bos_ids = encode_prompt(mock_bos_tokenizer, "Title: Foo", "raw")
    assert raw_bos_ids[:1] == [1] and raw_bos_ids[:2] != [1, 1]

    already_bos_ids = encode_prompt(mock_bos_tokenizer, "<s>Title: Foo", "raw")
    assert already_bos_ids[:1] == [1] and already_bos_ids[:2] != [1, 1]

    raw_no_bos_ids = encode_prompt(mock_no_bos_tokenizer, "Title: Foo", "raw")
    assert raw_no_bos_ids == mock_no_bos_tokenizer("Title: Foo", add_special_tokens=False)["input_ids"]

    chat_no_bos = render_chat(mock_no_bos_tokenizer, [{"role": "user", "content": "Hi"}])
    assert encode_prompt(mock_no_bos_tokenizer, chat_no_bos, "chat") == (
        mock_no_bos_tokenizer(chat_no_bos, add_special_tokens=False)["input_ids"]
    )
    with pytest.raises(ValueError, match="wrapper"):
        encode_prompt(mock_no_bos_tokenizer, "hi", "other")


def test_special_and_turn_end_ids(mock_no_bos_tokenizer):
    assert special_ids(mock_no_bos_tokenizer) == {0, 2, 3}
    assert turn_end_id(mock_no_bos_tokenizer) == 3
    assert turn_end_ids(mock_no_bos_tokenizer) == {3}
    assert stop_token_ids_for(_StubModel(), mock_no_bos_tokenizer) == {2, 3}


def test_turn_end_ids_qwen_tokenizer(tokenizer):
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert turn_end_id(tokenizer) == im_end
    assert im_end in turn_end_ids(tokenizer)
    assert encode_prompt(tokenizer, "Title: Test", "raw") == tokenizer("Title: Test", add_special_tokens=False)["input_ids"]


def test_find_stop_string_ties_and_escape_awareness():
    assert find_stop_string("abc", ()) is None
    assert find_stop_string("abc", ("\n",)) is None
    assert find_stop_string("a},\nb", ("},\n", "}\n")) == (1, "},\n")
    assert find_stop_string("a}\nb", ("},\n", "}\n")) == (1, "}\n")
    assert find_stop_string("a\nb},\nc", ("\n", "},\n")) == (1, "\n")

    json_stops = ('"\n}', '",\n', '"\n', '"}')
    assert find_stop_string('val\\"more"\n}', json_stops, escape_aware_quote=True) == (9, '"\n}')
    assert find_stop_string('val\\\\"\n}', json_stops, escape_aware_quote=True) == (5, '"\n}')
    assert find_stop_string('val\\\\\\"\n}"}', json_stops, escape_aware_quote=True) == (9, '"}')
    assert find_stop_string('val\\"\nmore"\n}', json_stops, escape_aware_quote=False) == (4, '"\n')
    assert find_stop_string('val\\"\nmore"\n}', json_stops, escape_aware_quote=True) == (10, '"\n}')
    with pytest.raises(ValueError, match="empty"):
        find_stop_string("abc", ("",))


def test_cut_generation_modes(mock_no_bos_tokenizer):
    tok, stops = mock_no_bos_tokenizer, {2, 3}
    res = cut_generation(tok("Alice, Bob\nextra")["input_ids"], tok, stops, ("\n",))
    assert isinstance(res, DecodedGeneration)
    assert (res.finish_reason, res.stop_kind, res.stop_token_id, res.matched_stop_str) == ("stop", "string", None, "\n")
    assert (res.raw_text, res.trimmed_text) == ("Alice, Bob\n", "Alice, Bob")
    assert tok.decode(res.token_ids, skip_special_tokens=True) == "Alice, Bob\n"

    tok_first = tok("Alice")["input_ids"] + [3] + tok("\n")["input_ids"]
    res_tok = cut_generation(tok_first, tok, stops, ("\n",))
    assert (res_tok.finish_reason, res_tok.stop_kind, res_tok.stop_token_id, res_tok.matched_stop_str) == (
        "stop", "token", 3, None,
    )
    assert res_tok.trimmed_text == "Alice"

    res_len = cut_generation(tok("Alice")["input_ids"], tok, stops, ("\n",))
    assert (res_len.finish_reason, res_len.stop_kind, res_len.stop_token_id, res_len.matched_stop_str) == (
        "length", "length", None, None,
    )

    res_json = cut_generation(tok('a\\"b"\n}tail')["input_ids"], tok, stops, ('"\n}', '"\n'), escape_aware_quote=True)
    assert (res_json.stop_kind, res_json.matched_stop_str, res_json.trimmed_text, res_json.raw_text) == (
        "string", '"\n}', 'a\\"b', 'a\\"b"\n}',
    )


def test_stop_string_criteria_per_row(mock_no_bos_tokenizer):
    tok = mock_no_bos_tokenizer
    row0 = tok("xx")["input_ids"] + tok("a\n")["input_ids"]
    row1 = tok("xx")["input_ids"] + tok("ab")["input_ids"]
    row2 = tok("xx")["input_ids"] + [3] + tok("\n")["input_ids"]
    crit = StopStringCriteria(2, tok, ("\n",), stop_tokens={3})
    out = crit(torch.tensor([row0, row1, row2], dtype=torch.long))
    assert out.dtype == torch.bool
    assert out.tolist() == [True, False, False]


def test_score_spans_guards_and_logits_to_keep(mock_no_bos_tokenizer):
    tok = mock_no_bos_tokenizer
    with pytest.raises(ValueError, match="eval"):
        score_spans(_StubModel(training=True), tok, [("a", [1], [2])], batch_size=2)
    with pytest.raises(ValueError, match="empty"):
        score_spans(_StubModel(), tok, [("a", [], [2])], batch_size=2)
    with pytest.raises(ValueError, match="empty"):
        score_spans(_StubModel(), tok, [("a", [1], [])], batch_size=2)
    with pytest.raises(ValueError, match="context_length"):
        score_spans(_StubModel(max_pos=4), tok, [("a", [1, 2], [3, 4, 5])], batch_size=2)
    with pytest.raises(ValueError, match="non-finite"):
        score_spans(_StubModel(return_nan=True), tok, [("a", [1], [2])], batch_size=1)
    with pytest.raises(ValueError, match="pad_token_id"):
        score_spans(_StubModel(), SimpleNamespace(pad_token_id=None, eos_token_id=None), [("a", [1], [2])], batch_size=1)

    stub = _StubModel()
    out = score_spans(stub, tok, [("r0", [1, 2], [3, 4, 5]), ("r1", [1, 2, 3, 4], [5])], batch_size=2)
    assert [len(x) for x in out] == [3, 1]
    assert stub.calls[0]["use_cache"] is False and stub.calls[0]["logits_to_keep"] == 4


def test_score_spans_matches_full_forward_tiny_model(tiny_model, tokenizer):
    p0 = tokenizer("Title: Alpha\nAuthors:", add_special_tokens=False)["input_ids"]
    t0 = tokenizer(" Alice", add_special_tokens=False)["input_ids"]
    p1 = tokenizer("Short:", add_special_tokens=False)["input_ids"]
    t1 = tokenizer(" Bob Smith", add_special_tokens=False)["input_ids"]

    batched = score_spans(tiny_model, tokenizer, [("0", p0, t0), ("1", p1, t1)], batch_size=2)
    with torch.no_grad():
        for (p, t), got in zip([(p0, t0), (p1, t1)], batched):
            ids = torch.tensor([p + t], dtype=torch.long)
            full_logits = tiny_model(input_ids=ids, use_cache=False).logits[0, len(p) - 1:-1].float()
            expected = torch.log_softmax(full_logits, dim=-1).gather(-1, torch.tensor(t).unsqueeze(-1)).squeeze(-1)
            for a, b in zip(got, expected.tolist()):
                assert a == pytest.approx(b, abs=1e-4)


def test_generate_and_score_tiny_model_and_real_stopping_criteria(tiny_model, tokenizer):
    p0 = tokenizer("Title: Alpha\nAuthors:", add_special_tokens=False)["input_ids"]
    p1 = tokenizer("Q: Who wrote Hamlet?", add_special_tokens=False)["input_ids"]

    plain = generate_and_score(tiny_model, tokenizer, [p0, p1], (), max_new_tokens=6, batch_size=2, score_batch_size=2)
    assert len(plain) == 2
    for row in plain:
        assert row["finish_reason"] in ("stop", "length")
        assert row["n_scored"] == len(row["token_ids"]) == len(row["token_logps"])
        if row["n_scored"] > 0:
            assert row["logp_mean"] == pytest.approx(row["logp_sum"] / row["n_scored"], abs=1e-6)
        assert (row["stop_logp"] is not None) == (row["stop_kind"] == "token")

    # Pass a stop string from row 0's continuation into real HF transformers model.generate.
    tok_text = tokenizer.decode(plain[0]["token_ids"][:1], skip_special_tokens=True)
    if tok_text:
        stopped = generate_and_score(
            tiny_model, tokenizer, [p0, p1], (tok_text,), max_new_tokens=6, batch_size=2, score_batch_size=2,
        )
        assert (stopped[0]["finish_reason"], stopped[0]["stop_kind"], stopped[0]["matched_stop_str"]) == (
            "stop", "string", tok_text,
        )
        assert stopped[0]["trimmed_text"] == "" and stopped[0]["stop_logp"] is None
        assert stopped[0]["n_scored"] == len(stopped[0]["token_ids"])
        # Verify real model.generate stops early when all rows hit stop string on step 1.
        both = generate_and_score(
            tiny_model, tokenizer, [p0, p0], (tok_text,), max_new_tokens=6, batch_size=2, score_batch_size=2,
        )
        assert all(r["stop_kind"] == "string" and len(r["token_ids"]) == 1 for r in both)


def test_generate_and_score_early_stop_and_empty_token_eos(mock_no_bos_tokenizer):
    tok = mock_no_bos_tokenizer
    a_id, b_id, nl_id = tok("ab\n")["input_ids"]
    stub = _GenStub([[a_id, b_id, nl_id, a_id, a_id], [3, a_id, b_id, a_id, a_id]])
    rows = generate_and_score(stub, tok, [[10, 11], [12]], ("\n",), max_new_tokens=5, batch_size=2, score_batch_size=2)
    assert stub.gen_kwargs["eos_token_id"] == [2, 3] and stub.gen_kwargs["repetition_penalty"] == 1.0
    assert (rows[0]["stop_kind"], rows[0]["trimmed_text"], rows[0]["raw_text"], rows[0]["n_scored"]) == (
        "string", "ab", "ab\n", 3,
    )
    assert rows[0]["stop_logp"] is None
    assert (rows[1]["stop_kind"], rows[1]["stop_token_id"], rows[1]["token_ids"], rows[1]["n_scored"]) == (
        "token", 3, [], 0,
    )
    assert rows[1]["logp_sum"] == 0.0 and rows[1]["logp_mean"] is None
    assert rows[1]["stop_logp"] == pytest.approx(-torch.log(torch.tensor(64.0)).item(), abs=1e-5)

    stub_early = _GenStub([[a_id, nl_id, a_id, a_id, a_id], [b_id, nl_id, a_id, a_id, a_id]])
    rows_early = generate_and_score(
        stub_early, tok, [[10, 11], [12]], ("\n",), max_new_tokens=5, batch_size=2, score_batch_size=2,
    )
    assert stub_early.generated_steps == 2
    assert [r["trimmed_text"] for r in rows_early] == ["a", "b"]


def test_input_device_prefers_embeddings_and_falls_back():
    emb = SimpleNamespace(weight=SimpleNamespace(device=torch.device("meta")))
    assert _input_device(SimpleNamespace(device=torch.device("cpu"), get_input_embeddings=lambda: emb)) == torch.device("meta")
    assert _input_device(SimpleNamespace(device=torch.device("cpu"), get_input_embeddings=lambda: SimpleNamespace())) == torch.device("cpu")
    assert _input_device(SimpleNamespace(device=torch.device("cpu"))) == torch.device("cpu")


def test_mixed_batch_padding_and_stop_kinds_parity(tiny_model, tokenizer):
    eos_id = tokenizer.eos_token_id
    a_id, b_id, nl_id, x_id = (tokenizer.encode(s, add_special_tokens=False)[0] for s in ("A", "B", "\n", "X"))
    p0 = tokenizer("Title: A", add_special_tokens=False)["input_ids"]
    p1 = tokenizer("Please list the complete verified authors for this historical work now:", add_special_tokens=False)["input_ids"]
    p2 = tokenizer("Title: Medium Book Here", add_special_tokens=False)["input_ids"]
    assert len(p0) < len(p2) < len(p1) and len({len(p0), len(p1), len(p2)}) == 3
    assert len(p1) - len(p0) >= 8
    scripts = {
        len(p0): [a_id, nl_id, x_id, x_id, x_id],   # string stop early + trailing tokens
        len(p1): [b_id, b_id, b_id, b_id, b_id],    # length limit (max_new_tokens=5)
        len(p2): [eos_id, x_id, x_id, x_id, x_id],  # immediate EOS (empty generation)
    }
    state = {"rows": [], "step": 0}
    def hook(_mod, args, kwargs, output):
        if kwargs.get("use_cache") is False:
            return output
        inp = kwargs["input_ids"] if kwargs.get("input_ids") is not None else args[0]
        if inp.shape[1] > 1:
            mask = kwargs.get("attention_mask")
            state["rows"] = [int(m.sum().item()) for m in mask] if mask is not None else [inp.shape[1]] * inp.shape[0]
            state["step"] = 0
        logits = output.logits.clone()
        for r, plen in enumerate(state["rows"]):
            if state["step"] < len(scripts[plen]):
                logits[r, -1, :], logits[r, -1, scripts[plen][state["step"]]] = -100.0, 100.0
        state["step"] += 1
        output.logits = logits
        return output
    handle = tiny_model.register_forward_hook(hook, with_kwargs=True)
    try:
        batched = generate_and_score(tiny_model, tokenizer, [p0, p1, p2], ("\n",), max_new_tokens=5, batch_size=3, score_batch_size=3)
        singles = [generate_and_score(tiny_model, tokenizer, [p], ("\n",), max_new_tokens=5, batch_size=1, score_batch_size=1)[0] for p in (p0, p1, p2)]
    finally:
        handle.remove()
    assert [(r["finish_reason"], r["stop_kind"]) for r in batched] == [("stop", "string"), ("length", "length"), ("stop", "token")]
    assert batched[0]["token_ids"] == [a_id, nl_id] and batched[0]["trimmed_text"] == "A"
    assert batched[1]["token_ids"] == [b_id] * 5 and batched[2]["token_ids"] == [] and batched[2]["stop_token_id"] == eos_id
    for b, s in zip(batched, singles, strict=True):
        for k in ("token_ids", "raw_text", "trimmed_text", "matched_stop_str", "stop_kind", "finish_reason", "stop_token_id", "n_scored"):
            assert b[k] == s[k]
        assert b["token_logps"] == pytest.approx(s["token_logps"], abs=1e-4)
        assert b["logp_sum"] == pytest.approx(s["logp_sum"], abs=1e-4)
        assert b["logp_mean"] == (pytest.approx(s["logp_mean"], abs=1e-4) if s["logp_mean"] is not None else None)
        assert b["stop_logp"] == (pytest.approx(s["stop_logp"], abs=1e-4) if s["stop_logp"] is not None else None)
