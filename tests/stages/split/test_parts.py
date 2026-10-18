"""Integer quotas per cell and the greedy assignment of whole blocks to build / tune / test
(elm.stages.split.parts)."""

from collections import Counter

import pandas as pd
import pytest

from elm.stages.split import blocks
from elm.stages.split.parts import assign_parts, quotas
from elm.stages.split.results import PARTS


def _with_blocks(toy):
    df = toy.labels[toy.labels["group"] != "notsure"].copy()
    keyed = {r.paper_id: blocks.block_keys(toy.authors[r.paper_id], r.field) for r in df.itertuples(index=False)}
    df["block_id"] = df["paper_id"].map(blocks.find_blocks(keyed))
    return df


def test_quotas_use_largest_remainders_and_give_every_part_at_least_one():
    t = {"build": 0.5, "tune": 0.1, "test": 0.4}
    assert quotas(4, t) == {"build": 2, "tune": 1, "test": 1}        # n x fraction would starve tune (2 / 0 / 2)
    assert quotas(3, t) == {"build": 1, "tune": 1, "test": 1}
    assert quotas(6, t) == {"build": 3, "tune": 1, "test": 2}
    assert quotas(40, t) == {"build": 20, "tune": 4, "test": 16}
    o = {"tune": 0.5, "test": 0.5}
    assert quotas(1, o) == {"tune": 1, "test": 0}                     # fewer papers than parts: no at-least-one rule
    assert quotas(2, o) == {"tune": 1, "test": 1}
    assert quotas(0, o) == {"tune": 0, "test": 0}
    assert quotas(5, {"build": 0, "tune": 0.5, "test": 0.5}) == {"tune": 3, "test": 2}   # a 0 fraction gets no paper
    assert quotas(5, {}) == {}
    assert all(sum(quotas(n, t).values()) == n and sum(quotas(n, o).values()) == n for n in range(100))
    with pytest.raises(ValueError, match="sum to 1"):
        quotas(5, {"build": 0.5, "test": 0.6})


def test_a_small_cell_still_gives_tune_a_paper():
    df = pd.DataFrame([{"paper_id": f"p{i}", "citation_bin": "0-2", "group": "known", "block_id": i} for i in range(4)])
    part = assign_parts(df, {"known": {"build": 0.5, "tune": 0.1, "test": 0.4}}, seed=1)
    assert Counter(part.values()) == {"build": 2, "tune": 1, "test": 1}


def test_singletons_approach_the_fractions_per_bin_and_group(toy_label_run):
    df = _with_blocks(toy_label_run)
    df["part"] = df["paper_id"].map(assign_parts(df, toy_label_run.fractions, seed=42))
    assert set(df["part"]) == set(PARTS) and df["part"].notna().all()
    for (b, g), cell in df.groupby(["citation_bin", "group"]):
        counts = cell["part"].value_counts()
        for p in PARTS:
            expected = len(cell) * toy_label_run.fractions[g].get(p, 0)
            assert abs(counts.get(p, 0) - expected) <= 1, (b, g, p, dict(counts))
    assert not ((df["group"] != "known") & (df["part"] == "build")).any()      # recalled and unknown never build


def test_a_block_spanning_two_bins_or_two_groups_stays_in_one_part(toy_label_run):
    df = _with_blocks(toy_label_run)
    part = assign_parts(df, toy_label_run.fractions, seed=42)
    b = df.set_index("paper_id")["block_id"]
    assert b["t00"] == b["u00"] and part["t00"] == part["u00"]                   # two bins, one block, one part
    assert b["t01"] == b["g00"] and part["t01"] == part["g00"] in ("tune", "test")   # a known and a recalled paper: never build
    assert b["t02"] != b["t00"]                                                  # chemistry: another block


def test_assignment_is_deterministic_and_depends_on_the_seed(toy_label_run):
    df = _with_blocks(toy_label_run)
    a, b = assign_parts(df, toy_label_run.fractions, 42), assign_parts(df, toy_label_run.fractions, 42)
    assert a == b and a != assign_parts(df, toy_label_run.fractions, 7)
    assert assign_parts(df.sample(frac=1, random_state=3), toy_label_run.fractions, 42) == a   # row order does not matter


def test_a_block_whose_groups_share_no_part_is_refused():
    df = pd.DataFrame([{"paper_id": "a", "citation_bin": "0-2", "group": "known", "block_id": 0},
                       {"paper_id": "b", "citation_bin": "0-2", "group": "recalled", "block_id": 0}])
    with pytest.raises(ValueError, match="share no part"):
        assign_parts(df, {"known": {"build": 1.0}, "recalled": {"test": 1.0}}, 1)
    assert assign_parts(df.iloc[:0], {"known": {"build": 1.0}}, 1) == {}
