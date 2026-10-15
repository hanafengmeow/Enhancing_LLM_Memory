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
    last, gen, n_fallback = norms.position_norms(tiny_model, tokenizer, prompts, answers, batch_size=8)
    assert last.shape == (2, N_LAYERS) and gen.shape[1] == N_LAYERS and (last > 0).all() and n_fallback == 0
    n_prompt = len(token_ids(tokenizer, prompts[0]))
    n_total = len(token_ids(tokenizer, prompts[0] + answers[0]))
    assert gen.shape[0] == n_total - n_prompt                                     # the second answer has no token
    states = hidden_states_at(tiny_model, tokenizer, [prompts[0] + answers[0]], [[n_prompt - 1, n_prompt]])[0]
    assert torch.allclose(last[0], states[0].norm(dim=-1), atol=1e-4) and torch.allclose(gen[0], states[1].norm(dim=-1), atol=1e-4)


def test_joined_ids_keep_the_prompt_tokens_or_fall_back(tiny_model, tokenizer, five_papers):
    """The gap stage's join rule: the prompt's ids come first unchanged; an answer whose join would merge
    with the prompt's last token is tokenised apart (fallback), so the last prompt token stays where it is."""
    prompt = norms.open_prompts(tokenizer, five_papers[:1])[0]
    prompt_ids = token_ids(tokenizer, prompt)
    ids, fallback = norms.joined_ids(tokenizer, prompt, "S. Wu; J. Park")
    assert ids[:len(prompt_ids)] == prompt_ids and not fallback and ids[len(prompt_ids):] == token_ids(tokenizer, "S. Wu; J. Park")
    merged = "\n\n" + "S. Wu"                                                     # joins onto the prompt's final "\n\n"
    ids2, fallback2 = norms.joined_ids(tokenizer, prompt, merged)
    assert ids2[:len(prompt_ids)] == prompt_ids and len(ids2) > len(prompt_ids)
    assert fallback2 == (token_ids(tokenizer, prompt + merged)[:len(prompt_ids)] != prompt_ids)
    last, gen, n_fb = norms.position_norms(tiny_model, tokenizer, [prompt], [merged], batch_size=8)
    assert n_fb == int(fallback2) and gen.shape[0] == len(ids2) - len(prompt_ids)


def test_typical_norm_table_columns_and_counts(tiny_model, tokenizer, five_papers):
    t = norms.typical_norm_table(tiny_model, tokenizer, five_papers[:2], max_new_tokens=3, batch_size=1)
    assert tuple(t.columns) == TYPICAL_NORM_COLUMNS and list(t["layer"]) == [0, 1, 2]
    assert (t["typical_norm"] > 0).all() and (t["n_papers"] == 2).all() and (t["n_positions"] >= 2).all()
    assert (t["n_positions"] <= 2 + 2 * 3).all()
