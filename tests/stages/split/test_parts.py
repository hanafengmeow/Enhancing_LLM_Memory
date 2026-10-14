"""Greedy assignment of whole blocks to build / tune / test (elm.stages.split.parts)."""

import pandas as pd
import pytest

from elm.stages.split import blocks
from elm.stages.split.parts import PARTS, assign_parts


def _with_blocks(toy):
    df = toy.labels[toy.labels["group"] != "excluded"].copy()
    keyed = {r.paper_id: blocks.author_keys(toy.authors[r.paper_id], r.field) for r in df.itertuples(index=False)}
    df["block_id"] = df["paper_id"].map(blocks.find_blocks(keyed))
    return df


def test_singletons_approach_the_fractions_per_bin_and_group(toy_label_run):
    df = _with_blocks(toy_label_run)
    df["part"] = df["paper_id"].map(assign_parts(df, toy_label_run.fractions, seed=42))
    assert set(df["part"]) == set(PARTS) and df["part"].notna().all()
    for (b, g), cell in df.groupby(["citation_bin", "group"]):
        counts = cell["part"].value_counts()
        for p in PARTS:
            expected = len(cell) * toy_label_run.fractions[g].get(p, 0)
            assert abs(counts.get(p, 0) - expected) <= 1, (b, g, p, dict(counts))
    assert not ((df["group"] != "target") & (df["part"] == "build")).any()      # guard and control never build


def test_a_block_spanning_two_bins_or_two_groups_stays_in_one_part(toy_label_run):
    df = _with_blocks(toy_label_run)
    part = assign_parts(df, toy_label_run.fractions, seed=42)
    b = df.set_index("paper_id")["block_id"]
    assert b["t00"] == b["u00"] and part["t00"] == part["u00"]                   # two bins, one block, one part
    assert b["t01"] == b["g00"] and part["t01"] == part["g00"] in ("tune", "test")   # a target with a guard: never build
    assert b["t02"] != b["t00"]                                                  # chemistry: another block


def test_assignment_is_deterministic_and_depends_on_the_seed(toy_label_run):
    df = _with_blocks(toy_label_run)
    a, b = assign_parts(df, toy_label_run.fractions, 42), assign_parts(df, toy_label_run.fractions, 42)
    assert a == b and a != assign_parts(df, toy_label_run.fractions, 7)
    assert assign_parts(df.sample(frac=1, random_state=3), toy_label_run.fractions, 42) == a   # row order does not matter


def test_a_block_whose_groups_share_no_part_is_refused():
    df = pd.DataFrame([{"paper_id": "a", "citation_bin": "0-2", "group": "target", "block_id": 0},
                       {"paper_id": "b", "citation_bin": "0-2", "group": "guard", "block_id": 0}])
    with pytest.raises(ValueError, match="share no part"):
        assign_parts(df, {"target": {"build": 1.0}, "guard": {"test": 1.0}}, 1)
    assert assign_parts(df.iloc[:0], {"target": {"build": 1.0}}, 1) == {}
