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


def test_logit_lens_at_the_last_layer_is_the_models_own_distribution(tiny_model, tokenizer, prompts):
    """The final norm and lm_head on the last layer's state give the model's logits at that position; a lower layer
    gives another distribution. rank 1 = the most probable token; log p and entropy from the same log-softmax."""
    from elm.llm.states import LENS_KEYS, logit_lens
    text = prompts[0] + "S. Wu; J. Park"
    enc = _encode(tokenizer, text)
    ids = enc["input_ids"][0].tolist()
    positions = [len(ids) - 6, len(ids) - 1]
    states = hidden_states_at(tiny_model, tokenizer, [text], [positions])[0]           # [2, n_layers, d]
    targets = [ids[positions[0] + 1], ids[0]]
    lens = logit_lens(tiny_model, states, targets, batch_size=1)
    assert set(lens) == set(LENS_KEYS) and all(t.shape == (2, N_LAYERS) for t in lens.values())
    with torch.no_grad():
        logits = tiny_model(**enc).logits[0].float()                                  # [T, V]
    for k, (p, t) in enumerate(zip(positions, targets)):
        logp = torch.log_softmax(logits[p], dim=-1)
        assert lens["logp"][k, -1].item() == pytest.approx(logp[t].item(), abs=1e-4)
        assert lens["rank"][k, -1].item() == int((logits[p] > logits[p, t]).sum()) + 1
        assert lens["entropy"][k, -1].item() == pytest.approx(float(-(logp.exp() * logp).sum()), abs=1e-4)
    top = int(torch.argmax(logits[positions[1]]))
    assert logit_lens(tiny_model, states[1:], [top])["rank"][0, -1].item() == 1
    assert lens["rank"].dtype == torch.int64 and lens["logp"].dtype == torch.float32
    assert not torch.allclose(lens["logp"][:, 0], lens["logp"][:, -1])                 # layer 0 reads differently
    with pytest.raises(ValueError):
        logit_lens(tiny_model, states, [1])


def test_logit_lens_runs_in_float32_with_the_lm_head_cast_once(tiny_model, tokenizer, prompts):
    """A bf16 lm_head ties often (0.125 apart at logit 20), so the lens casts the weight to float32 once (lens_weight)
    and computes the logits there: the result equals a float32 computation by hand on a bf16 copy of the model, with
    or without the weight given."""
    import copy

    from elm.llm.states import LENS_DTYPE, lens_weight, logit_lens
    half = copy.deepcopy(tiny_model).to(torch.bfloat16)
    text = prompts[0] + "S. Wu"
    ids = _encode(tokenizer, text)["input_ids"][0].tolist()
    states = hidden_states_at(half, tokenizer, [text], [[-1]])[0]           # [1, n_layers, d] float32 from a bf16 model
    w = lens_weight(half)
    assert LENS_DTYPE == torch.float32 and w.dtype == torch.float32 and half.lm_head.weight.dtype == torch.bfloat16
    lens = logit_lens(half, states, [ids[0]], weight=w)
    with torch.no_grad():
        logits = torch.nn.functional.linear(half.model.norm(states[:, -1]).to(torch.float32), w)   # [1, V] in float32
    logp = torch.log_softmax(logits, dim=-1)
    assert logits.dtype == torch.float32
    assert lens["logp"][0, -1].item() == pytest.approx(logp[0, ids[0]].item(), abs=1e-5)
    assert lens["rank"][0, -1].item() == int((logits[0] > logits[0, ids[0]]).sum()) + 1
    assert lens["entropy"][0, -1].item() == pytest.approx(float(-(logp.exp() * logp).sum()), abs=1e-5)
    without = logit_lens(half, states, [ids[0]])                               # the weight cast inside: the same
    assert torch.equal(without["rank"], lens["rank"]) and torch.allclose(without["logp"], lens["logp"])
