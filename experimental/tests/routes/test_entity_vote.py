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


def test_name_auc_compares_votes_and_forward_on_the_same_names():
    # Codex's fixture: a true key (2 votes, forward -2), a wrong key (1 vote, -3), a wrong key with no forward score
    # (4 votes). On the common names both AUCs are 1.0, so the paired difference is 0; votes over all names is 0.5.
    import importlib.util
    from pathlib import Path
    f = Path(__file__).resolve().parents[2] / "scripts" / "routes" / "entity_vote.py"
    spec = importlib.util.spec_from_file_location("routes_entity_vote", f)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    base = {"paper_id": "p", "arm": "starts@8", "band": "<=32", "block_id": "b"}
    rows = [{**base, "true": 1, "branches": 2, "texts": 2, "best_forward_mean": -2.0},
            {**base, "true": 0, "branches": 1, "texts": 1, "best_forward_mean": -3.0},
            {**base, "true": 0, "branches": 4, "texts": 4, "best_forward_mean": None}]
    row = next(r for r in script.name_auc(rows, 50, 1, 0.95) if r["band"] == "all")
    assert row["auc_votes_branches"] == 0.5
    assert row["common_auc_votes"] == 1.0 and row["common_auc_forward"] == 1.0
    assert row["common_votes_minus_forward"] == 0.0 and row["names_scored_share"] == 2 / 3
