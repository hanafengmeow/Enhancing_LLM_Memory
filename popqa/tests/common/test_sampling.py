"""sampling.py, copied from gen_select (sample/sampling.py at fd4b5768), with its tests copied from
gen_select/tests/sample/test_sampling.py on popqa's open question: "no cut" really reaches generate as no cut (the model's own top_k 20 / top_p 0.95 are not used); the
seed of a batch is fixed by the base seed, the paper and the sample index of its first row. Tiny random model, CPU.
(That a run draws with that seed is tested in test_pipeline.py.)"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from popqa.common.sampling import batch_seed, sampling_kwargs  # noqa: E402


def test_no_cut_overrides_the_models_own_top_k_and_top_p(tiny_model):
    config, _ = tiny_model._prepare_generation_config(None, **sampling_kwargs(0.7, None, None))
    assert (config.top_k, config.top_p, config.min_p, config.temperature) == (0, 1.0, None, 0.7)
    config, _ = tiny_model._prepare_generation_config(None, **sampling_kwargs(0.7, 0.8, 20))
    assert (config.top_k, config.top_p) == (20, 0.8)


def test_the_batch_seed_is_fixed_by_base_seed_paper_and_sample_index():
    assert batch_seed(42, "p1", 0) == 2479813433217965923                  # sha256("42:p1:0")[:8] >> 1, every run
    assert len({batch_seed(42, "p1", 0), batch_seed(43, "p1", 0), batch_seed(42, "p1", 1), batch_seed(42, "p2", 0)}) == 4
    assert 0 <= batch_seed(42, "p1", 0) < 2 ** 63


def _stopping_model(tiny_model, tokenizer):
    """The tiny model with the end-of-turn token's logit raised, so some sampled rows stop early and some run on."""
    import copy
    model = copy.deepcopy(tiny_model)
    with torch.no_grad():
        model.lm_head.weight[tokenizer.convert_tokens_to_ids("<|im_end|>")] *= 40
    return model


def _teacher_forced(model, ids):
    with torch.no_grad():
        return torch.log_softmax(model(torch.tensor([ids])).logits[0].float(), -1)


PROMPTS = ["What is John Finlay's occupation?", "What is the capital of Tattnall County?", "Who was the director of Pilot?",
           "In what city was Valdemar III of Denmark born?", "What genre is Them?", "Who is the father of Zeus?",
           "What sport does the forward position participate in?", "Where did Martin A. Foran die?"]


def test_the_recorded_log_p_is_the_models_own_before_temperature_and_cut(tiny_model, tokenizer):
    """The log p each answer carries, its end token's included, equals a teacher-forced pass over the prompt and the
    answer: the model's own distribution, not the temperature-0.5, top-k-5 one the tokens were drawn from. The batch
    mixes rows that stop early with rows cut at the token limit."""
    from popqa.common.sampling import generate_sampled
    from shared_core.llm.batching import token_ids
    from popqa.common.prompt import open_prompt
    model = _stopping_model(tiny_model, tokenizer)
    prompts = [open_prompt(tokenizer, q) for q in PROMPTS]
    out = generate_sampled(model, tokenizer, prompts, seed=7, max_new_tokens=6, temperature=0.5, top_p=None, top_k=5)
    assert {s.end_logp is None for s in out} == {True, False}                 # both kinds of row in one batch
    for prompt, s in zip(prompts, out):
        ids = token_ids(tokenizer, prompt)
        written = s.answer.token_ids + ([s.answer.stop_token_id] if s.end_logp is not None else [])
        logp = _teacher_forced(model, ids + written)
        want = [logp[len(ids) - 1 + i, t].item() for i, t in enumerate(written)]
        assert len(s.token_logp) == s.answer.n_tokens and (s.end_logp is None) == (s.answer.finish_reason == "length")
        assert s.token_logp + ([s.end_logp] if s.end_logp is not None else []) == pytest.approx(want, abs=1e-4)


def test_recording_the_log_p_does_not_change_the_draw(tiny_model, tokenizer):
    from popqa.common.sampling import generate_sampled, sampling_kwargs
    from shared_core.llm.batching import pad_rows, pad_token_id, token_ids
    from shared_core.llm.generation import stop_token_ids
    from popqa.common.prompt import open_prompt
    model = _stopping_model(tiny_model, tokenizer)
    prompts = [open_prompt(tokenizer, q) for q in PROMPTS]
    recorded = generate_sampled(model, tokenizer, prompts, seed=11, max_new_tokens=6, temperature=0.5, top_p=None, top_k=5)
    pad, stops = pad_token_id(tokenizer), stop_token_ids(model, tokenizer)
    ids, mask = pad_rows([token_ids(tokenizer, p) for p in prompts], pad, "left", model.device)
    torch.manual_seed(11)
    plain = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=6, pad_token_id=pad,
                           eos_token_id=sorted(stops), **sampling_kwargs(0.5, None, 5))
    for s, row in zip(recorded, plain[:, ids.shape[1]:].tolist()):
        assert row[:s.answer.n_tokens] == s.answer.token_ids


def test_a_log_p_is_written_in_its_shortest_exact_float32_form():
    from popqa.common.sampling import _short
    for x in (-0.00134515762329101562, -12.345678901234, -1e-7):
        assert np.float32(_short(x)) == np.float32(x) and len(repr(_short(x))) <= 14
