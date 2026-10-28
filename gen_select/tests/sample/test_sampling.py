"""sampling.py: "no cut" really reaches generate as no cut (the model's own top_k 20 / top_p 0.95 are not used); the
seed of a batch is fixed by the base seed, the paper and the sample index of its first row. Tiny random model, CPU.
(That a run draws with that seed is tested in test_pipeline.py.)"""

import pytest

pytest.importorskip("torch")

from gen_select.sample.sampling import batch_seed, sampling_kwargs  # noqa: E402


def test_no_cut_overrides_the_models_own_top_k_and_top_p(tiny_model):
    config, _ = tiny_model._prepare_generation_config(None, **sampling_kwargs(0.7, None, None))
    assert (config.top_k, config.top_p, config.min_p, config.temperature) == (0, 1.0, None, 0.7)
    config, _ = tiny_model._prepare_generation_config(None, **sampling_kwargs(0.7, 0.8, 20))
    assert (config.top_k, config.top_p) == (20, 0.8)


def test_the_batch_seed_is_fixed_by_base_seed_paper_and_sample_index():
    assert batch_seed(42, "p1", 0) == 2479813433217965923                  # sha256("42:p1:0")[:8] >> 1, every run
    assert len({batch_seed(42, "p1", 0), batch_seed(43, "p1", 0), batch_seed(42, "p1", 1), batch_seed(42, "p2", 0)}) == 4
    assert 0 <= batch_seed(42, "p1", 0) < 2 ** 63
