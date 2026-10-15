"""llm/states.py: states at chosen positions at every layer equal the model's own outputs (the raw output
of the last layer, not the final norm's), and a left-padded batch equals the single runs."""

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from elm.llm.states import hidden_states_at  # noqa: E402

N_LAYERS, HIDDEN = 3, 32


def _encode(tokenizer, text):
    return tokenizer(text, return_tensors="pt", add_special_tokens=False)


def _raw_outputs(model, enc):
    """The output of every decoder layer for one text, captured by hooks: ``[n_layers, T, d]``."""
    raw = [None] * N_LAYERS

    def keep(L):
        return lambda m, a, out: raw.__setitem__(L, (out[0] if isinstance(out, tuple) else out)[0].detach().float())
    handles = [layer.register_forward_hook(keep(L)) for L, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    for h in handles:
        h.remove()
    return torch.stack(raw), out.hidden_states


def last_token_states(model, tokenizer, texts):
    """The state at the last token of each text, every layer: ``[n_texts, n_layers, d]`` (hidden_states_at's
    default position)."""
    return torch.stack([s[0] for s in hidden_states_at(model, tokenizer, texts)])


def test_last_token_states_are_the_raw_layer_outputs(tiny_model, tokenizer, prompt):
    hs = last_token_states(tiny_model, tokenizer, [prompt])[0]
    assert hs.shape == (N_LAYERS, HIDDEN) and hs.dtype == torch.float32 and hs.device.type == "cpu"
    raw, reported = _raw_outputs(tiny_model, _encode(tokenizer, prompt))
    assert len(reported) == N_LAYERS + 1                                  # embeddings + every layer
    for L in range(N_LAYERS):
        assert torch.allclose(hs[L], raw[L, -1], atol=1e-6)
    for L in range(N_LAYERS - 1):                                        # below the last layer both agree
        assert torch.allclose(hs[L], reported[L + 1][0, -1].float(), atol=1e-6)
    assert not torch.allclose(hs[-1], reported[-1][0, -1].float(), atol=1e-3)   # the last reported one is normed


def test_batch_equals_one_at_a_time(tiny_model, tokenizer, prompt):
    texts = [prompt, prompt + "A", "short text"]
    batch = last_token_states(tiny_model, tokenizer, texts)
    assert batch.shape == (3, N_LAYERS, HIDDEN)
    for i, t in enumerate(texts):
        assert torch.allclose(batch[i], last_token_states(tiny_model, tokenizer, [t])[0], atol=1e-4)
    for i, s in enumerate(hidden_states_at(tiny_model, tokenizer, texts, batch_size=2)):
        assert torch.allclose(s[0], batch[i], atol=1e-4)


def test_several_positions_per_text(tiny_model, tokenizer, prompts):
    positions = [[0, 3, -1], [-2, -1], [5]]
    states = hidden_states_at(tiny_model, tokenizer, prompts, positions)
    assert [s.shape for s in states] == [(3, N_LAYERS, HIDDEN), (2, N_LAYERS, HIDDEN), (1, N_LAYERS, HIDDEN)]
    for text, pos, s in zip(prompts, positions, states):
        raw, _ = _raw_outputs(tiny_model, _encode(tokenizer, text))       # [n_layers, T, d]
        for k, p in enumerate(pos):
            assert torch.allclose(s[k], raw[:, p], atol=1e-4), (text[:20], p)


def test_bad_positions_are_refused(tiny_model, tokenizer, prompts):
    with pytest.raises(IndexError):
        hidden_states_at(tiny_model, tokenizer, prompts[:1], [[10_000]])
    with pytest.raises(ValueError):
        hidden_states_at(tiny_model, tokenizer, prompts, [[-1]])
