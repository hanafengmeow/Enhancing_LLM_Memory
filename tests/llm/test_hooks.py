"""llm/hooks.py: SteeringHook adds alpha * vector at exactly the positions each mode promises,
during prefill and during every decode step (tiny random model, CPU)."""

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from elm.llm.hooks import SteeringHook  # noqa: E402
from elm.llm.local import generate_greedy  # noqa: E402

HIDDEN = 32
LAYER, ALPHA = 1, 3.0
MAX_NEW = 6


def _encode(tokenizer, text):
    return tokenizer(text, return_tensors="pt", add_special_tokens=False)


class Recorder:
    """Records, for every call of one layer, its raw output and what the
    NEXT layer actually received. The difference is what the hook added."""

    def __init__(self, model, layer):
        self.raw, self.passed_on = [], []
        layers = model.model.layers
        # Registered BEFORE the SteeringHook, so it sees the unchanged output.
        self.h1 = layers[layer].register_forward_hook(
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


def _generate_with(model, tokenizer, prompt, vector, positions):
    """Run generate with the hook on; return what was added at each layer call."""
    rec = Recorder(model, LAYER)
    hook = SteeringHook(model, LAYER, vector, alpha=ALPHA, positions=positions)
    try:
        generate_greedy(model, tokenizer, prompt, MAX_NEW)
    finally:
        hook.remove()
        rec.remove()
    return rec.added()


def test_generation_is_one_prefill_then_single_token_steps(tiny_model, tokenizer, prompt, vector):
    # The hook tells prefill from decoding by the sequence length, so check it.
    added = _generate_with(tiny_model, tokenizer, prompt, vector, "all")
    n_prompt = _encode(tokenizer, prompt)["input_ids"].shape[1]
    assert added[0].shape[1] == n_prompt and n_prompt > 1
    assert len(added) >= 2
    assert all(a.shape[1] == 1 for a in added[1:])
    assert len(added) <= MAX_NEW


@pytest.mark.parametrize("positions", ["all", "generated", "p1_and_generated"])
def test_hook_adds_vector_at_the_promised_positions(tiny_model, tokenizer, prompt, vector, positions):
    added = _generate_with(tiny_model, tokenizer, prompt, vector, positions)
    want = ALPHA * vector
    zero = torch.zeros(HIDDEN)

    prefill, steps = added[0][0], [a[0, 0] for a in added[1:]]   # [seq, hidden], [hidden]...
    if positions == "all":
        assert torch.allclose(prefill, want.expand_as(prefill), atol=1e-4)
    elif positions == "generated":
        assert torch.allclose(prefill, torch.zeros_like(prefill), atol=1e-6)
    else:  # p1_and_generated: only the last prompt token
        assert torch.allclose(prefill[:-1], torch.zeros_like(prefill[:-1]), atol=1e-6)
        assert torch.allclose(prefill[-1], want, atol=1e-4)
        assert not torch.allclose(prefill[-1], zero, atol=1e-4)

    assert steps, "no decode steps were recorded"
    for s in steps:                                              # every generated token
        assert torch.allclose(s, want, atol=1e-4)


def test_hook_changes_logits_and_remove_restores_them(tiny_model, tokenizer, prompt, vector):
    enc = _encode(tokenizer, prompt)
    with torch.no_grad():
        base = tiny_model(**enc).logits[0, -1].clone()
        with SteeringHook(tiny_model, LAYER, vector, alpha=50.0, positions="all"):
            steered = tiny_model(**enc).logits[0, -1].clone()
        after = tiny_model(**enc).logits[0, -1].clone()          # hook removed by the `with`
        with SteeringHook(tiny_model, LAYER, vector, alpha=0.0, positions="all"):
            alpha_zero = tiny_model(**enc).logits[0, -1].clone()
        with SteeringHook(tiny_model, LAYER, vector, alpha=50.0, positions="generated"):
            prefill_only = tiny_model(**enc).logits[0, -1].clone()
    assert not torch.allclose(base, steered, atol=1e-3)
    assert torch.allclose(base, after)
    assert torch.allclose(base, alpha_zero)
    assert torch.allclose(base, prefill_only)                # "generated" leaves the prompt alone


def test_hook_rejects_unknown_position_mode(tiny_model, vector):
    with pytest.raises(ValueError):
        SteeringHook(tiny_model, LAYER, vector, positions="everywhere")


def test_hook_with_prompt_len_steers_only_the_answer_part(tiny_model, tokenizer, prompt, vector):
    # Teacher forcing: prompt + answer in one pass. With prompt_len, "generated"
    # adds the vector from position prompt_len on, "p1_and_generated" from prompt_len - 1.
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
