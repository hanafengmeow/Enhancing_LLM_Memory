"""Entity voting: once per branch, keys by surname + initial, the most frequent surface form, the share and top rules,
and the per-text sensitivity when branches converge on one text."""

import pytest

from experimental.routes.entity_vote import emit, pool_names


def _c(text):
    return {"text": text, "finish_reason": "stop"}


POOL = [_c("Arthur N. Popper; Richard R. Fay"),
        _c("A. N. Popper; Richard R. Fay; Richard R. Fay"),     # Fay twice in one branch counts once
        _c("Ana M. Popper; Richard R. Fay"),                     # same key popper_a: a merge the read must show
        _c("John Smith"),
        _c("John Smith")]                                       # the same text twice


def test_counts_once_per_branch_and_per_text():
    names, units = pool_names(POOL)
    assert units == {"branches": 5, "texts": 4}
    fay = next(e for e in names.values() if "Richard R. Fay" in e["forms"])
    assert fay["branches"] == 3 and fay["texts"] == 3
    smith = next(e for e in names.values() if "John Smith" in e["forms"])
    assert smith["branches"] == 2 and smith["texts"] == 1
    popper = [e for e in names.values() if any("Popper" in f for f in e["forms"])]
    assert len(popper) == 1 and popper[0]["branches"] == 3        # three surface forms, one key
    assert popper[0]["cands"] == {0, 1, 2} and smith["cands"] == {3, 4}


def test_rules():
    names, units = pool_names(POOL)
    assert emit(names, units, "share:0.5") == ["Arthur N. Popper", "Richard R. Fay"]     # 3 of 5 each; Popper seen first
    assert emit(names, units, "top:3") == ["Arthur N. Popper", "Richard R. Fay", "John Smith"]
    assert emit(names, units, "share:0.5", unit="texts") == ["Arthur N. Popper", "Richard R. Fay"]  # 3 of 4 texts
    assert emit(names, units, "share:0.3", unit="texts") == ["Arthur N. Popper", "Richard R. Fay"]  # Smith 1 of 4
    assert emit(names, units, "share:0.3") == ["Arthur N. Popper", "Richard R. Fay", "John Smith"]  # Smith 2 of 5
    with pytest.raises(ValueError):
        emit(names, units, "vote:2")
    with pytest.raises(ValueError):
        emit(names, units, "top:2", unit="papers")
