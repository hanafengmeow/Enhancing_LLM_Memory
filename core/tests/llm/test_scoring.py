"""llm/scoring.py: batched letter probabilities equal single ones. Tiny random model, CPU. (CAA's tests of the
candidate log p and the name spans were left out of the copy with that code.)"""

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from shared_core.authorship.questions.mc4 import LETTERS4, mc_messages  # noqa: E402
from shared_core.llm.batching import token_ids  # noqa: E402
from shared_core.llm.chat import render_chat  # noqa: E402
from shared_core.llm.hooks import Steer  # noqa: E402
from shared_core.llm.scoring import NonFiniteProbabilityError, letter_probs, letter_probs_batch, letter_readout_batch, letter_token_ids  # noqa: E402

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


# ── candidates: the cached path ──────────────────────────────────────────────
