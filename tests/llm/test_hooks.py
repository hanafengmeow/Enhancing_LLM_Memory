"""llm/hooks.py: the push lands at exactly the positions each mode promises, per row, in a left-padded
batch with a vector per row, and under the pre-v3 call (positions=, alpha=, prompt_len=). Tiny random
model, CPU."""

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from elm.llm.batching import assistant_starts, token_ids  # noqa: E402
from elm.llm.generation import generate_batch, generate_greedy  # noqa: E402
from elm.llm.hooks import POSITION_MODES, Steer, SteeringHook, start_positions  # noqa: E402

HIDDEN = 32
LAYER, ALPHA = 1, 3.0
MAX_NEW = 4


def _encode(tokenizer, text):
    return tokenizer(text, return_tensors="pt", add_special_tokens=False)


class Recorder:
    """Records, for every call of one layer, its raw output and what the NEXT layer received: the
    difference is what the hook added."""

    def __init__(self, model, layer):
        self.raw, self.passed_on = [], []
        layers = model.model.layers
        self.h1 = layers[layer].register_forward_hook(          # registered BEFORE the SteeringHook
            lambda m, a, out: self.raw.append((out[0] if isinstance(out, tuple) else out).detach().clone()))
        self.h2 = layers[layer + 1].register_forward_pre_hook(
            lambda m, args, kwargs: self.passed_on.append(
                (args[0] if args else kwargs["hidden_states"]).detach().clone()),
            with_kwargs=True)

    def added(self):
        return [p - r for p, r in zip(self.passed_on, self.raw)]

    def remove(self):
        self.h1.remove()
        self.h2.remove()


# ── start positions ──────────────────────────────────────────────────────────

def test_start_positions_of_the_four_modes():
    assert int(start_positions("all")) == 0
    assert int(start_positions("p1_and_generated", 10)) == 9 and int(start_positions("generated_only", 10)) == 10
    assert start_positions("p1_and_generated", [10, 12]).tolist() == [9, 11]
    assert start_positions("assistant_turn", [10, 12], assistant_start=[3, 5]).tolist() == [3, 5]
    assert int(start_positions("generated", 10)) == 10                                 # the old name
    for bad in (dict(mode="assistant_turn", prompt_len=10), dict(mode="generated_only"),
                dict(mode="assistant_turn", assistant_start=[3, -1]), dict(mode="everywhere")):
        with pytest.raises(ValueError):
            start_positions(**bad)


# ── the four modes, per row, in a left-padded batch ──────────────────────────

@pytest.mark.parametrize("mode", POSITION_MODES)
def test_modes_push_exactly_the_promised_tokens_of_each_row(tiny_model, tokenizer, prompts, mode):
    rows = [token_ids(tokenizer, p) for p in prompts]
    vectors = torch.randn(3, HIDDEN, generator=torch.Generator().manual_seed(2))
    alphas = torch.tensor([1.0, 2.0, 3.0])
    rec = Recorder(tiny_model, LAYER)
    try:
        generate_batch(tiny_model, tokenizer, prompts, MAX_NEW, steer=Steer(LAYER, vectors, alphas, mode))
    finally:
        rec.remove()
    added = rec.added()
    prefill, width = added[0], added[0].shape[1]                           # [3, T, d]
    starts = start_positions(mode, [len(r) for r in rows], assistant_starts(tokenizer, rows)).tolist()
    for r, row in enumerate(rows):
        want, pad = alphas[r] * vectors[r], width - len(row)
        for content in range(len(row)):                                   # the real tokens of the row
            got = prefill[r, pad + content]
            if content >= (starts[r] if mode != "all" else 0):
                assert torch.allclose(got, want, atol=1e-4), (mode, r, content)
            else:
                assert torch.allclose(got, torch.zeros(HIDDEN), atol=1e-6), (mode, r, content)
        for step in added[1:]:                                              # every generated token, every mode
            assert torch.allclose(step[r, 0], want, atol=1e-4)
    assert len(added) >= 2 and all(a.shape[1] == 1 for a in added[1:])


def test_rows_with_different_vectors_equal_singles(tiny_model, tokenizer, prompts):
    vectors = torch.randn(3, HIDDEN, generator=torch.Generator().manual_seed(3))
    alphas = torch.tensor([20.0, 30.0, 40.0])
    plain = generate_batch(tiny_model, tokenizer, prompts, MAX_NEW)
    batch = generate_batch(tiny_model, tokenizer, prompts, MAX_NEW, steer=Steer(LAYER, vectors, alphas, "all"))
    for r, p in enumerate(prompts):
        single = generate_batch(tiny_model, tokenizer, [p], MAX_NEW, steer=Steer(LAYER, vectors[r], float(alphas[r]), "all"))[0]
        assert batch[r].token_ids == single.token_ids
    assert any(b.token_ids != p.token_ids for b, p in zip(batch, plain))     # the push did something


def test_alpha_zero_equals_no_hook(tiny_model, tokenizer, prompts, vector):
    enc = _encode(tokenizer, prompts[0])
    with torch.no_grad():
        base = tiny_model(**enc).logits
        with Steer(LAYER, vector, 0.0, "all").hook(tiny_model):
            zero = tiny_model(**enc).logits
    assert torch.equal(base, zero)
    plain = generate_batch(tiny_model, tokenizer, prompts, MAX_NEW)
    steered = generate_batch(tiny_model, tokenizer, prompts, MAX_NEW, steer=Steer(LAYER, vector, 0.0, "p1_and_generated"))
    assert [g.token_ids for g in plain] == [g.token_ids for g in steered]


def test_steer_rows_and_checks():
    v = torch.randn(4, HIDDEN)
    s = Steer(LAYER, v, [1.0, 2.0, 3.0, 4.0], "generated")               # the old name is mapped
    assert s.mode == "generated_only" and isinstance(s.alpha_abs, torch.Tensor)
    part = s.rows(1, 3)
    assert torch.equal(part.vectors, v[1:3]) and part.alpha_abs.tolist() == [2.0, 3.0]
    shared = Steer(LAYER, v[0], 2.0).rows(1, 3)
    assert shared.vectors.shape == (HIDDEN,) and shared.alpha_abs == 2.0
    with pytest.raises(ValueError):
        Steer(LAYER, v, 1.0, "everywhere")


def test_hook_rejects_bad_shapes(tiny_model, tokenizer, prompts):
    with pytest.raises(ValueError):
        SteeringHook(tiny_model, LAYER, torch.randn(2, 3, HIDDEN))
    with SteeringHook(tiny_model, LAYER, torch.randn(2, HIDDEN), 1.0, "all"), pytest.raises(ValueError):
        generate_batch(tiny_model, tokenizer, prompts, 1)                   # 2 vectors for 3 rows


# ── the pre-v3 call: positions=, alpha=, prompt_len= ─────────────────────────

def _generate_with(model, tokenizer, prompt, vector, positions):
    rec = Recorder(model, LAYER)
    hook = SteeringHook(model, LAYER, vector, alpha=ALPHA, positions=positions)
    try:
        generate_greedy(model, tokenizer, prompt, MAX_NEW)
    finally:
        hook.remove()
        rec.remove()
    return rec.added()


@pytest.mark.parametrize("positions", ["all", "generated", "p1_and_generated"])
def test_legacy_call_infers_the_prompt_from_the_prefill(tiny_model, tokenizer, prompt, vector, positions):
    added = _generate_with(tiny_model, tokenizer, prompt, vector, positions)
    want = ALPHA * vector
    prefill, steps = added[0][0], [a[0, 0] for a in added[1:]]
    assert prefill.shape[0] == _encode(tokenizer, prompt)["input_ids"].shape[1] > 1
    if positions == "all":
        assert torch.allclose(prefill, want.expand_as(prefill), atol=1e-4)
    elif positions == "generated":
        assert torch.allclose(prefill, torch.zeros_like(prefill), atol=1e-6)
    else:
        assert torch.allclose(prefill[:-1], torch.zeros_like(prefill[:-1]), atol=1e-6)
        assert torch.allclose(prefill[-1], want, atol=1e-4)
    assert steps and all(torch.allclose(s, want, atol=1e-4) for s in steps)


def test_legacy_hook_changes_logits_and_remove_restores_them(tiny_model, tokenizer, prompt, vector):
    enc = _encode(tokenizer, prompt)
    with torch.no_grad():
        base = tiny_model(**enc).logits[0, -1].clone()
        with SteeringHook(tiny_model, LAYER, vector, alpha=50.0, positions="all"):
            steered = tiny_model(**enc).logits[0, -1].clone()
        after = tiny_model(**enc).logits[0, -1].clone()
        with SteeringHook(tiny_model, LAYER, vector, alpha=50.0, positions="generated"):
            prefill_only = tiny_model(**enc).logits[0, -1].clone()
    assert not torch.allclose(base, steered, atol=1e-3)
    assert torch.allclose(base, after) and torch.allclose(base, prefill_only)


def test_hook_rejects_unknown_position_mode(tiny_model, vector):
    with pytest.raises(ValueError):
        SteeringHook(tiny_model, LAYER, vector, positions="everywhere")


def test_a_layer_call_without_position_ids_is_refused_not_guessed(tiny_model, vector):
    """Another transformers version that stops passing position_ids to the layers must stop the run with
    the version in the message (an arange would push the pads of a left-padded batch)."""
    import transformers
    with SteeringHook(tiny_model, LAYER, vector, 1.0, "all") as hook:
        hidden = torch.zeros(2, 3, HIDDEN)
        with pytest.raises(RuntimeError, match="position_ids") as e:
            hook._hook(None, (), {"cache_position": torch.arange(3)}, (hidden,))
        assert transformers.__version__ in str(e.value)
        out = hook._hook(None, (), {"position_ids": torch.arange(3)[None]}, (hidden,))[0]      # with them: the push lands
        assert torch.allclose(out, vector.expand_as(out), atol=1e-6)


def test_legacy_prompt_len_steers_only_the_answer_part(tiny_model, tokenizer, prompt, vector):
    enc = _encode(tokenizer, prompt + "A; B")
    n_prompt = _encode(tokenizer, prompt)["input_ids"].shape[1]
    for positions, start in (("generated", n_prompt), ("p1_and_generated", n_prompt - 1)):
        rec = Recorder(tiny_model, LAYER)
        with SteeringHook(tiny_model, LAYER, vector, alpha=ALPHA, positions=positions, prompt_len=n_prompt), torch.no_grad():
            tiny_model(**enc)
        rec.remove()
        added = rec.added()[0][0]
        assert torch.allclose(added[:start], torch.zeros_like(added[:start]), atol=1e-6)
        assert torch.allclose(added[start:], (ALPHA * vector).expand_as(added[start:]), atol=1e-4)


def test_continued_pass_without_prompt_len_is_refused(tiny_model, tokenizer, prompt, vector):
    enc = _encode(tokenizer, prompt)
    with SteeringHook(tiny_model, LAYER, vector, positions="p1_and_generated"), torch.no_grad(), pytest.raises(ValueError):
        tiny_model(**enc, position_ids=torch.arange(5, 5 + enc["input_ids"].shape[1])[None])
