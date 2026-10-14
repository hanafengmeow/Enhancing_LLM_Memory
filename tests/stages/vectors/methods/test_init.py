"""The registry of the ways to build a steering vector (elm.stages.vectors.methods)."""

import pytest

pytest.importorskip("torch")

from elm.stages.vectors import methods  # noqa: E402


def test_caa_is_the_default_and_contrast_b_is_kept_apart():
    from elm.common.config import load_config
    assert list(methods.CAA_METHODS) == ["one_swap", "all_swap"] and list(methods.OTHER_METHODS) == ["open_names"]
    assert load_config()["vectors"]["variants"] == ["one_swap", "all_swap"]      # CAA only by default
    assert methods.check_variants(["one_swap", "all_swap"]) == ["one_swap", "all_swap"]
    assert methods.check_variants(["open_names"]) == ["open_names"]                # alone, on purpose
    with pytest.raises(SystemExit, match="not CAA"):
        methods.check_variants(["one_swap", "open_names"])
    with pytest.raises(SystemExit, match="unknown"):
        methods.check_variants(["nope"])
    assert methods.is_caa_or_control("one_swap_mean") and methods.is_caa_or_control("random0")
    assert not methods.is_caa_or_control("open_names_mean")


def test_caa_vectors_leaves_contrast_b_out():
    import torch
    from elm.stages.vectors.results import caa_vectors
    names = ["one_swap_mean", "all_swap_pca", "open_names_mean", "open_names_wmean", "random0"]
    vecs = {n: torch.zeros(1) for n in names}
    assert sorted(caa_vectors(vecs)) == ["all_swap_pca", "one_swap_mean", "random0"]


def test_registry_names_and_options():
    assert list(methods.CONTRAST_METHODS) == ["one_swap", "all_swap", "open_names"]
    assert methods.CONTRAST_METHODS["one_swap"][1] == {"distractor": "same_field_swap"}
    assert methods.CONTRAST_METHODS["all_swap"][1] == {"distractor": "random_field"}
    from elm.stages.vectors.methods.random_control import NAME as RANDOM
    assert RANDOM == "random" and methods.CAA_GROUP == "caa"
    assert not hasattr(methods, "CONTROLS") and not hasattr(methods, "old_style")   # removed 2026-10-14 (decision 2026-10-13)
    assert methods.run_group(["one_swap", "all_swap"]) == "caa" and methods.run_group(["open_names"]) == "open_names"


def test_diff_function_gives_the_position_of_each_method(tiny_model, tokenizer, papers):
    diff, position = methods.diff_function("all_swap", tiny_model, tokenizer)
    assert position == "last token (answer letter)" and diff(papers[0]).shape == (3, 32)
    _, position = methods.diff_function("open_names", tiny_model, tokenizer, {})
    assert position == "first token of each name in the replayed answer"
