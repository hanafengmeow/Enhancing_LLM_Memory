"""The typical hidden-state norm per layer (elm.stages.vectors.norms) on the tiny random model."""

import pytest

torch = pytest.importorskip("torch")

from elm.llm.batching import token_ids  # noqa: E402
from elm.llm.states import hidden_states_at  # noqa: E402
from elm.stages.vectors import norms  # noqa: E402
from elm.stages.vectors.results import TYPICAL_NORM_COLUMNS  # noqa: E402

N_LAYERS = 3


def test_position_norms_read_the_last_prompt_token_and_the_answer(tiny_model, tokenizer, five_papers):
    prompts = norms.open_prompts(tokenizer, five_papers[:2])
    answers = ["S. Wu; J. Park", ""]
    last, gen = norms.position_norms(tiny_model, tokenizer, prompts, answers)
    assert last.shape == (2, N_LAYERS) and gen.shape[1] == N_LAYERS and (last > 0).all()
    n_prompt = len(token_ids(tokenizer, prompts[0]))
    n_total = len(token_ids(tokenizer, prompts[0] + answers[0]))
    assert gen.shape[0] == n_total - n_prompt                                     # the second answer has no token
    states = hidden_states_at(tiny_model, tokenizer, [prompts[0] + answers[0]], [[n_prompt - 1, n_prompt]])[0]
    assert torch.allclose(last[0], states[0].norm(dim=-1), atol=1e-4) and torch.allclose(gen[0], states[1].norm(dim=-1), atol=1e-4)


def test_typical_norm_table_columns_and_counts(tiny_model, tokenizer, five_papers):
    t = norms.typical_norm_table(tiny_model, tokenizer, five_papers[:2], max_new_tokens=3)
    assert tuple(t.columns) == TYPICAL_NORM_COLUMNS and list(t["layer"]) == [0, 1, 2]
    assert (t["typical_norm"] > 0).all() and (t["n_papers"] == 2).all() and (t["n_positions"] >= 2).all()
    assert (t["n_positions"] <= 2 + 2 * 3).all()
