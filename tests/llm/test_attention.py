"""llm/attention.py: the attention mass of chosen positions onto a span of key tokens, per layer and head, read under
eager attention: a position sums to 1 over the whole row, puts 0 on keys after it (causal), the mass onto a span equals
the weights transformers reports with output_attentions, a left-padded batch equals the single runs, and the model's
attention implementation is restored after the pass."""

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from elm.llm.attention import EAGER, attention_mass_of_ids, eager_attention  # noqa: E402
from elm.llm.batching import token_ids  # noqa: E402

N_LAYERS, N_HEADS = 3, 2


def _reported_weights(model, ids):
    """transformers' own attentions for one text under eager attention: ``[n_layers, n_heads, T, T]``."""
    with eager_attention(model), torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), output_attentions=True)
    return torch.stack([a[0].float() for a in out.attentions])


def test_mass_over_the_whole_row_is_one_and_zero_after_the_position(tiny_model, tokenizer, prompts):
    rows = [token_ids(tokenizer, p) for p in prompts[:2]]
    n = len(rows[0])
    whole = attention_mass_of_ids(tiny_model, tokenizer, rows[:1], [[0, 3, -1]], [(0, n)])[0]
    assert whole.shape == (3, N_LAYERS, N_HEADS) and whole.dtype == torch.float32
    assert torch.allclose(whole, torch.ones_like(whole), atol=1e-4)
    later = attention_mass_of_ids(tiny_model, tokenizer, rows[:1], [[3]], [(4, n)])[0]   # keys after the query: causal
    assert torch.allclose(later, torch.zeros_like(later), atol=1e-6)


def test_mass_onto_a_span_equals_the_reported_weights(tiny_model, tokenizer, prompts):
    ids = token_ids(tokenizer, prompts[0])
    span, positions = (5, 12), [8, 20, len(ids) - 1]
    mass = attention_mass_of_ids(tiny_model, tokenizer, [ids], [positions], [span])[0]
    reported = _reported_weights(tiny_model, ids)                       # [n_layers, n_heads, T, T]
    for k, q in enumerate(positions):
        assert torch.allclose(mass[k], reported[:, :, q, span[0]:span[1]].sum(-1), atol=1e-5), q


def test_batch_equals_one_at_a_time_and_eager_is_restored(tiny_model, tokenizer, prompts):
    rows = [token_ids(tokenizer, p) for p in prompts]
    spans = [(2, 9), (1, 4), (3, 15)]
    positions = [[10, -1], [-1], [20, 25, -1]]
    before = tiny_model.config._attn_implementation
    batched = attention_mass_of_ids(tiny_model, tokenizer, rows, positions, spans, batch_size=3)
    assert tiny_model.config._attn_implementation == before and before != EAGER
    for i, (row, pos, span) in enumerate(zip(rows, positions, spans)):
        single = attention_mass_of_ids(tiny_model, tokenizer, [row], [pos], [span])[0]
        assert batched[i].shape == (len(pos), N_LAYERS, N_HEADS)
        assert torch.allclose(batched[i], single, atol=1e-4), i


def test_bad_spans_and_positions_are_refused(tiny_model, tokenizer, prompts):
    rows = [token_ids(tokenizer, prompts[0])]
    with pytest.raises(IndexError, match="span"):
        attention_mass_of_ids(tiny_model, tokenizer, rows, [[-1]], [(0, 10_000)])
    with pytest.raises(IndexError, match="position"):
        attention_mass_of_ids(tiny_model, tokenizer, rows, [[10_000]], [(0, 3)])
    with pytest.raises(ValueError):
        attention_mass_of_ids(tiny_model, tokenizer, rows, [[-1], [-1]], [(0, 3)])
    with pytest.raises(RuntimeError, match="not eager"):                 # the hook refuses an implementation without weights
        from elm.llm import attention
        attention._mass_of_rows(tiny_model, rows, [[-1]], [(0, 3)], tokenizer.pad_token_id)


def test_one_eager_pass_gives_the_states_and_the_masses_of_the_separate_passes(tiny_model, tokenizer, prompts):
    """states_and_mass_of_ids reads both from one forward pass per batch: the states equal hidden_states_of_ids's,
    the masses equal attention_mass_of_ids's, the implementation is restored, and bad inputs are refused."""
    from elm.llm.attention import states_and_mass_of_ids
    from elm.llm.states import hidden_states_of_ids
    rows = [token_ids(tokenizer, p) for p in prompts]
    spans = [(2, 9), (1, 4), (3, 15)]
    positions = [[10, -1], [-1], [20, 25, -1]]
    before = tiny_model.config._attn_implementation
    states, masses = states_and_mass_of_ids(tiny_model, tokenizer, rows, positions, spans, batch_size=2)
    assert tiny_model.config._attn_implementation == before and before != EAGER
    sep_states = hidden_states_of_ids(tiny_model, tokenizer, rows, positions, batch_size=2)
    sep_masses = attention_mass_of_ids(tiny_model, tokenizer, rows, positions, spans, batch_size=2)
    for i, pos in enumerate(positions):
        assert states[i].shape == (len(pos), N_LAYERS, 32) and states[i].dtype == torch.float32
        assert torch.allclose(states[i], sep_states[i], atol=1e-4), i
        assert torch.allclose(masses[i], sep_masses[i], atol=1e-5), i
    with pytest.raises(ValueError):
        states_and_mass_of_ids(tiny_model, tokenizer, rows, positions[:2], spans)
    with pytest.raises(IndexError, match="span"):
        states_and_mass_of_ids(tiny_model, tokenizer, rows, positions, [(0, 10_000)] * 3)
