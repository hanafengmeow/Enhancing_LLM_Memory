"""sampling.py: "no cut" really reaches generate as no cut (the model's own top_k 20 / top_p 0.95 are not used). Tiny
random model, CPU. (That one seed draws the same samples again is tested by test_pipeline's second run.)"""

import pytest

pytest.importorskip("torch")

from gen_select.sample.sampling import sampling_kwargs  # noqa: E402


def test_no_cut_overrides_the_models_own_top_k_and_top_p(tiny_model):
    config, _ = tiny_model._prepare_generation_config(None, **sampling_kwargs(0.7, None, None))
    assert (config.top_k, config.top_p, config.min_p, config.temperature) == (0, 1.0, None, 0.7)
    config, _ = tiny_model._prepare_generation_config(None, **sampling_kwargs(0.7, 0.8, 20))
    assert (config.top_k, config.top_p) == (20, 0.8)

