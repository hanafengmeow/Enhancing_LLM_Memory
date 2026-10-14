"""The registry of the ways to build a steering vector (elm.stages.vectors.methods)."""

import pytest

pytest.importorskip("torch")

from elm.stages.vectors import methods  # noqa: E402


def test_the_plan_v3_methods_and_the_parked_one():
    from elm.common.config import load_config
    assert list(methods.METHODS) == ["c1", "c2"] and list(methods.PARKED) == ["open_names"]
    assert methods.run_group("c1") == "caa" and methods.run_group("c2") == "open_answer"
    assert load_config()["vectors"]["method"] == "c1"
    assert methods.method_module("open_names").NAME == "open_names"             # importable, never default
    with pytest.raises(ValueError, match="unknown"):
        methods.method_module("one_swap")                                        # the old distractor variants are gone
    assert not hasattr(methods, "CAA_METHODS") and not hasattr(methods, "CONTROLS")


@pytest.mark.parametrize("name", ["c1", "c2"])
def test_every_method_has_the_contract(name):
    m = methods.method_module(name)
    assert m.NAME == name and isinstance(m.GROUP, str) and isinstance(m.POSITION, str)
    assert m.DIFF_SCALE in (1.0, 2.0) and callable(m.contrast) and callable(m.contrast_function)
