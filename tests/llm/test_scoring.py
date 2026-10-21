"""llm/scoring.py: batched letter probabilities equal single ones; the cached candidate path equals the
uncached path and the singles, for 3 candidates x 2 settings; the per-name token spans decode back to the
names. Tiny random model, CPU."""

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from elm.authorship.questions.mc4 import LETTERS4, mc_messages  # noqa: E402
from elm.llm.batching import token_ids  # noqa: E402
from elm.llm.chat import render_chat  # noqa: E402
from elm.llm.hooks import POSITION_MODES, Steer  # noqa: E402
from elm.llm.scoring import (  # noqa: E402
    NonFiniteProbabilityError, candidate_logprobs, candidate_tokens, letter_probs,
    letter_probs_batch, letter_readout_batch, letter_token_ids, name_spans,
)

HIDDEN = 32
LAYER = 1
CANDIDATES = ["S. Wu; J. Park", "A. One; B. Two; C. Three", "Some Body"]


def _encode(tokenizer, text):
    return tokenizer(text, return_tensors="pt", add_special_tokens=False)


# ── letters ──────────────────────────────────────────────────────────────────

def test_letter_token_ids(tokenizer):
    ids = letter_token_ids(tokenizer, LETTERS4)
    assert list(ids) == ["A", "B", "C", "D"]
    assert all(len(v) == 2 and len(set(v)) == 2 for v in ids.values())      # "A" and " A"


def test_letters_are_single_tokens_and_the_template_survives(tokenizer):
    for letter in LETTERS4:
        assert len(tokenizer.encode(letter, add_special_tokens=False)) == 1
        assert len(tokenizer.encode(" " + letter, add_special_tokens=False)) == 1
    ids = token_ids(tokenizer, render_chat(tokenizer, mc_messages("Question?\nAnswer:")))
    assert ids[0] == tokenizer.convert_tokens_to_ids("<|im_start|>")


def test_letter_probs_hand_check(tiny_model, tokenizer, prompt):
    probs, chosen = letter_probs(tiny_model, tokenizer, prompt, LETTERS4)
    with torch.no_grad():
        p = torch.softmax(tiny_model(**_encode(tokenizer, prompt)).logits[0, -1].float(), dim=-1)
    ids = letter_token_ids(tokenizer, LETTERS4)
    for letter in LETTERS4:
        assert probs[letter] == pytest.approx(float(p[ids[letter]].sum()), rel=1e-5)
    assert chosen == max(probs, key=probs.get) and 0 < sum(probs.values()) < 1


def test_letter_probs_batch_equals_singles(tiny_model, tokenizer, prompt, prompts):
    texts = [prompt, *prompts]
    batch = letter_probs_batch(tiny_model, tokenizer, texts, LETTERS4)
    halves = letter_probs_batch(tiny_model, tokenizer, texts, LETTERS4, batch_size=2)
    for t, (p, chosen), (ph, ch) in zip(texts, batch, halves):
        single, s_chosen = letter_probs(tiny_model, tokenizer, t, LETTERS4)
        for L in LETTERS4:
            assert p[L] == pytest.approx(single[L], abs=1e-5) and ph[L] == pytest.approx(single[L], abs=1e-5)
        assert chosen == ch == s_chosen
    steered = letter_probs_batch(tiny_model, tokenizer, texts, LETTERS4, steer=Steer(LAYER, torch.randn(HIDDEN), 50.0, "all"))
    assert any(s[0][L] != pytest.approx(b[0][L], rel=1e-3) for s, b in zip(steered, batch) for L in LETTERS4)


def test_letter_readout_keeps_each_letter_token_and_the_top_tokens(tiny_model, tokenizer, prompt, prompts):
    texts = [prompt, *prompts]
    readouts = letter_readout_batch(tiny_model, tokenizer, texts, LETTERS4, batch_size=2, top_k=5)
    assert [(r.probs, r.chosen) for r in readouts] == letter_probs_batch(tiny_model, tokenizer, texts, LETTERS4, batch_size=2)
    ids = letter_token_ids(tokenizer, LETTERS4)
    for t, r in zip(texts, readouts):
        with torch.no_grad():
            p = torch.softmax(tiny_model(**_encode(tokenizer, t)).logits[0, -1].float(), dim=-1)
        assert r.mass == pytest.approx(sum(r.probs.values())) and r.chosen == max(r.probs, key=r.probs.get)
        for L in LETTERS4:                                                 # "A" and " A" apart, keyed by their text
            assert [tokenizer.decode([i]) for i in ids[L]] == [L, " " + L]
            for i in ids[L]:
                assert r.token_probs[tokenizer.decode([i])] == pytest.approx(float(p[i]), rel=1e-4, abs=1e-9)
        top = torch.topk(p, 5)
        assert [i for i, _, _ in r.top_tokens] == top.indices.tolist()
        assert [q for _, _, q in r.top_tokens] == pytest.approx(top.values.tolist(), rel=1e-4)
        assert [x for _, x, _ in r.top_tokens] == [tokenizer.decode([i]) for i in top.indices.tolist()]
    assert all(r.top_tokens == [] for r in letter_readout_batch(tiny_model, tokenizer, texts, LETTERS4, top_k=0))


class _BrokenModel:
    """Logits with a NaN (or an infinity) in every row, as broken weights or an overflow give."""

    def __init__(self, vocab, value):
        self.vocab, self.value, self.device = vocab, value, torch.device("cpu")

    def __call__(self, input_ids, **kw):
        from types import SimpleNamespace
        logits = torch.zeros((input_ids.shape[0], 1, self.vocab))
        logits[:, :, 0] = self.value
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_letter_probabilities_raise_instead_of_choosing_a(tokenizer, prompt, value):
    with pytest.raises(NonFiniteProbabilityError, match="not finite"):
        letter_probs_batch(_BrokenModel(len(tokenizer), value), tokenizer, [prompt], LETTERS4)


# ── candidates: tokens and names ─────────────────────────────────────────────

def test_name_spans_decode_back_to_the_names(tokenizer, prompts):
    prompt = prompts[0]
    prompt_ids = token_ids(tokenizer, prompt)
    for text, names in (("S. Wu; J. Park", ["S. Wu;", " J. Park"]),
                        ("A. One; B. Two; C. Three", ["A. One;", " B. Two;", " C. Three"]),
                        ("Some Body", ["Some Body"])):
        ids, spans, fallback = candidate_tokens(tokenizer, prompt, prompt_ids, text)
        assert not fallback and len(spans) == len(names) and spans[0][0] == 0 and spans[-1][1] == len(ids)
        assert [tokenizer.decode(ids[s:e]) for s, e in spans] == names        # the ";" stays with its name
    ids, spans, _ = candidate_tokens(tokenizer, prompt, prompt_ids, "S. Wu; J. Park<|im_end|>")
    assert tokenizer.decode(ids[spans[-1][0]:spans[-1][1]]) == " J. Park<|im_end|>"   # the end token: last name
    assert name_spans("", []) == [(0, 0)]


def test_candidate_tokenised_apart_when_the_join_changes_the_prompt(tokenizer):
    prompt = "Hello wor"
    ids, spans, fallback = candidate_tokens(tokenizer, prompt, token_ids(tokenizer, prompt), "ld")
    assert fallback and ids == token_ids(tokenizer, "ld") and spans == [(0, len(ids))]


# ── candidates: the cached path ──────────────────────────────────────────────

@pytest.mark.parametrize("mode", POSITION_MODES)
def test_cached_equals_uncached_and_singles_for_3_candidates_x_2_settings(tiny_model, tokenizer, prompts, mode):
    prompt = prompts[2]
    g = torch.Generator().manual_seed(4)
    v1, v2 = torch.randn(HIDDEN, generator=g), torch.randn(HIDDEN, generator=g)
    rows = CANDIDATES * 2
    vectors = torch.stack([v1] * 3 + [v2] * 3)
    alphas = torch.tensor([20.0] * 3 + [40.0] * 3)
    steer = Steer(LAYER, vectors, alphas, mode)
    cached = candidate_logprobs(tiny_model, tokenizer, prompt, rows, steer=steer, batch_size=4)
    uncached = candidate_logprobs(tiny_model, tokenizer, prompt, rows, steer=steer, cache_prompt=False)
    for r, (c, u) in enumerate(zip(cached, uncached)):
        single = candidate_logprobs(tiny_model, tokenizer, prompt, [rows[r]],
                                    steer=Steer(LAYER, vectors[r], float(alphas[r]), mode), cache_prompt=False)[0]
        assert c.token_ids == u.token_ids == single.token_ids and c.names == u.names == single.names
        assert c.token_logp == pytest.approx(u.token_logp, abs=1e-4)
        assert c.token_logp == pytest.approx(single.token_logp, abs=1e-4)
        assert c.total < 0 and len(c.name_logp()) == len(c.names)
    assert cached[0].total != pytest.approx(cached[3].total, abs=1e-3)            # the two settings differ
    plain = candidate_logprobs(tiny_model, tokenizer, prompt, CANDIDATES)
    assert plain[0].total != pytest.approx(cached[0].total, abs=1e-3)              # and both differ from no push


def test_unsteered_cached_equals_hand_computation(tiny_model, tokenizer, prompt):
    conts = ["A. One; B. Two", "Some Body; Other One", ""]
    scores = candidate_logprobs(tiny_model, tokenizer, prompt, conts)
    n_prompt = len(token_ids(tokenizer, prompt))
    for text, s in zip(conts[:2], scores[:2]):
        ids = token_ids(tokenizer, prompt + text)
        with torch.no_grad():
            lp = torch.log_softmax(tiny_model(input_ids=torch.tensor([ids])).logits[0].float(), -1)
        hand = [float(lp[t - 1, ids[t]]) for t in range(n_prompt, len(ids))]      # token t is predicted at t-1
        assert s.token_logp == pytest.approx(hand, abs=1e-4) and s.n_tokens == len(hand)
    assert scores[2].n_tokens == 0 and scores[2].total == 0.0 and scores[2].names == [(0, 0)]


def test_alpha_zero_equals_no_push(tiny_model, tokenizer, prompts, vector):
    plain = candidate_logprobs(tiny_model, tokenizer, prompts[1], CANDIDATES)
    zero = candidate_logprobs(tiny_model, tokenizer, prompts[1], CANDIDATES, steer=Steer(LAYER, vector, 0.0, "all"))
    for p, z in zip(plain, zero):
        assert p.token_logp == pytest.approx(z.token_logp, abs=1e-6)


def test_span_tokens_cover_the_characters_of_a_name(tokenizer, prompts):
    """The token span of characters [start, end): the leading space of " Smith" belongs to the name, the ";" after
    it does not; a span outside the text has no tokens."""
    from elm.llm.scoring import candidate_offsets, span_tokens
    prompt = prompts[0]
    text = "A. Smith; B. Jones"
    ids, offsets, fallback = candidate_offsets(tokenizer, prompt, token_ids(tokenizer, prompt), text)
    assert not fallback and len(ids) == len(offsets) and offsets[0] == (0, 1)
    first, last = span_tokens(offsets, text.index("B. Jones"), len(text))
    assert tokenizer.decode(ids[first:last + 1]) == " B. Jones"
    first, last = span_tokens(offsets, 0, len("A. Smith"))
    assert tokenizer.decode(ids[first:last + 1]) == "A. Smith" and tokenizer.decode([ids[last + 1]]) == ";"
    assert span_tokens(offsets, len(text), len(text) + 5) is None and span_tokens(offsets, 3, 3) is None
    ids2, spans, fb = candidate_tokens(tokenizer, prompt, token_ids(tokenizer, prompt), text)
    assert ids2 == ids and spans == name_spans(text, offsets)                      # the same join rule, unchanged
