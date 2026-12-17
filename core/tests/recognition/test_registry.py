"""recognition/registry.py: a method name gives its module; an unknown name is refused."""

import pytest

from shared_core.recognition import registry
from shared_core.recognition.schema import METHOD_NAMES


def test_the_registry_holds_exactly_the_method_names():
    assert tuple(registry.METHODS) == METHOD_NAMES == ("binary", "comparative")


def test_binary_is_scheme_a():
    from shared_core.recognition import binary
    module = registry.method("binary")
    assert module is binary
    assert all(callable(getattr(module, f)) for f in ("items", "score_rows", "scores"))
    assert isinstance(module.ROW_COLUMNS, dict)


@pytest.mark.parametrize("name", ["", "Binary", "binary ", "probe", "comparative_v2"])
def test_an_unknown_method_is_refused(name):
    with pytest.raises(ValueError, match="unknown recognition method"):
        registry.method(name)
