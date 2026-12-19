"""B3, the controls Codex read out of the original replay (2026-12-18): the top filter by path probability followed
by a re-selection by A, ties to the smaller option, and the 18 validation-tuned cut-offs (at least tau; frequency as a
share of K), which are controls only and never columns to fit."""

import copy
import math

import numpy as np
import pytest

from experimental.selector_v3b import adapter, contract, fixtures, sources
from experimental.selector_v3b.rules import indicators as rules

SETTINGS = sources.load_config()["b3"]
B_RATES = {1: 0.5, 2: 0.25, 3: 0.75, 4: 0.5, 5: 0.0, 6: 1.0}


def item_of(paper_id: str) -> dict:
    row = next(r for r in fixtures.bundle_rows() if r["paper_id"] == paper_id)
    return adapter.item_from_v2_bundle(row, fixtures.split(), **fixtures.VIEW)[0]


def pair(item: dict, slot: int, candidate_id: int) -> dict:
    return {**{k: item[k] for k in contract.ITEM_KEY}, "incumbent_slot": slot, "candidate_id": candidate_id}


def candidate(item: dict, candidate_id: int) -> dict:
    return next(c for c in item["candidates"] if c["candidate_id"] == candidate_id)


def table(item: dict, pairs: list[dict], settings: dict = SETTINGS, b_rates=None) -> list[dict]:
    matrix, names, _ = rules.pair_indicators(item, pairs, settings, b_rates)
    assert matrix.shape == (len(pairs), len(names))
    return [dict(zip(names, row)) for row in matrix.tolist()]


def test_the_top_filter_then_reselects_by_a_as_many_names_as_greedy_wrote():
    """The replayed top filter (Codex, 2026-12-18): keep the top N of the pool by path probability (descending, then
    the smaller option), then re-select by A (descending, then the smaller option) as many names as Greedy wrote."""
    item = item_of("p-basic")                # Greedy wrote 3 names; by probability: Ann, Dee, A. Lee, Fay, Bob, Eve
    sizes = {**SETTINGS, "top_filter_prob_sizes": [3, 4, 30]}
    bob_dee, ann_alee = table(item, rules.zip_pairs(item), sizes)
    # top 3 = Ann 1.5, Dee 2.5, A. Lee 0.5: all three re-selected. Bob Kay is out, Dee Roe in; Ann Lee stays in
    assert (bob_dee["rule_top_prob3_then_a"], ann_alee["rule_top_prob3_then_a"]) == (1, 0)
    # top 4 adds Fay Orr 3.0: by A Fay, Dee, Ann; A. Lee is no longer re-selected
    assert (bob_dee["rule_top_prob4_then_a"], ann_alee["rule_top_prob4_then_a"]) == (1, 0)
    row, = table(item, [pair(item, 1, 3)], sizes)                   # Bob Kay <- A. Lee
    assert (row["rule_top_prob3_then_a"], row["rule_top_prob4_then_a"], row["rule_top_prob30_then_a"]) == (1, 0, 0)
    assert row["rule_top_prob30_then_a"] == row["rule_equal_a"]     # the whole pool: the equal-count re-selection by A


def test_ties_of_a_reselection_go_to_the_smaller_option():
    item = item_of("p-ties")                 # Ian Moss 0.25 (option 1) and Kai Lund 0.25 (option 3) tie in A
    for c in item["candidates"]:
        c["path_prob_sum"] = 0.1             # one probability for all: the filter keeps the smaller options
    small = {**SETTINGS, "top_filter_prob_sizes": [3]}
    rows = table(item, [pair(item, 0, 3), pair(item, 1, 3), pair(item, 1, 4)], small)
    # top 3 by probability, ties by option: 1 Ian Moss, 2 Jo Park, 3 Kai Lund; Greedy wrote 2 names; by A: Ian Moss
    # 0.25 before Kai Lund 0.25 (the smaller option), then Jo Park -0.75 is out
    assert [r["rule_top_prob3_then_a"] for r in rows] == [0, 1, 0]   # (Jo Park <- Kai Lund) only; Lia Chen is filtered
    assert [r["rule_equal_a"] for r in rows] == [0, 0, 1]            # whole pool by A: Max Ito 4.0, Lia Chen 1.0


# -- the tuned cut-offs -------------------------------------------------------------------------------------------

CUTS = ("rule_a_cutoff_old", "rule_a_cutoff_new", "rule_freq_cutoff_old", "rule_freq_cutoff_new")


def with_cutoffs(*runs: dict) -> dict:
    return {**SETTINGS, "cutoffs": {**SETTINGS["cutoffs"], "runs": [*SETTINGS["cutoffs"]["runs"], *runs]}}


def test_the_settings_hold_the_18_historical_cut_offs_one_per_model_k_and_signal():
    runs = SETTINGS["cutoffs"]["runs"]
    assert len(runs) == 18 and SETTINGS["cutoffs"]["source_commit"] == "cbe28154"
    assert {(r["model"], r["k"], r["signal"]) for r in runs} == {
        (m, k, s) for m in ("qwen3-32b", "qwen2.5-72b", "llama-3.3-70b") for k in (8, 16, 32) for s in ("a", "freq")}
    assert all(r["run"].endswith("-select-v1") and isinstance(r["tau"], float) for r in runs)
    assert all(0.0 < r["tau"] <= 1.0 for r in runs if r["signal"] == "freq")       # a share of K


def test_the_stored_cut_offs_are_the_runs_calibration_tau_when_the_commit_is_here():
    import json
    import subprocess
    commit = SETTINGS["cutoffs"]["source_commit"]
    repo = sources.FOLDER.parent
    if subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{commit}^{{commit}}"]).returncode != 0:
        pytest.skip(f"commit {commit} (branch method-v4) is not in this repository")
    for r in SETTINGS["cutoffs"]["runs"]:
        card = subprocess.run(["git", "-C", str(repo), "show",
                               f"{commit}:starts_choice/data/runs/select/{r['run']}/run.json"], capture_output=True)
        card = json.loads(card.stdout)
        assert card["calibration"]["tau"] == r["tau"], r["run"]
        assert (card["settings"]["model"], card["settings"]["k"]) == (r["model"], r["k"])
        assert card["settings"]["method"] == {"a": "binary", "freq": "frequency"}[r["signal"]]


def test_a_view_without_a_calibration_has_the_four_columns_as_nan_and_reported_unavailable():
    item = item_of("p-basic")                                        # the fixture model has no historical run
    matrix, names, report = rules.pair_indicators(item, rules.zip_pairs(item), SETTINGS)
    for name in CUTS:
        assert np.isnan(matrix[:, names.index(name)]).all()
        entry = next(r for r in report if r["name"] == name)
        assert entry["state"] == contract.UNAVAILABLE and "no historical calibration" in entry["reason"]


def test_a_cut_off_is_at_least_tau_and_frequency_is_the_share_of_k():
    item = item_of("p-basic")                                        # K 8
    paper = {"task": "starts_choice", "model": "tiny-model"}
    cut = with_cutoffs({**paper, "k": 8, "signal": "a", "run": "x-select-v1", "tau": 2.5},
                       {**paper, "k": 8, "signal": "freq", "run": "y-select-v1", "tau": 0.5})
    bob_dee, ann_alee = table(item, rules.zip_pairs(item), cut)
    # Bob Kay -2.0, 1/8; Dee Roe 2.5 (exactly tau: passes), 4/8 (exactly tau: passes)
    assert [bob_dee[n] for n in CUTS] == [0, 1, 0, 1]
    # Ann Lee 1.5, 5/8; A. Lee 0.5, 3/8
    assert [ann_alee[n] for n in CUTS] == [0, 0, 1, 0]
    other_k = with_cutoffs({**paper, "k": 16, "signal": "a", "run": "x-select-v1", "tau": 0.0})
    assert math.isnan(table(item, rules.zip_pairs(item), other_k)[0]["rule_a_cutoff_new"])    # another K's tau: not used
    twice = with_cutoffs({**paper, "k": 8, "signal": "a", "run": "x", "tau": 1.0},
                         {**paper, "k": 8, "signal": "a", "run": "y", "tau": 2.0})
    with pytest.raises(contract.ContractError, match="two calibrations"):
        rules.pair_indicators(item, rules.zip_pairs(item), twice)


def test_the_cut_off_columns_are_controls_only_never_columns_to_fit():
    assert tuple(rules.control_only(SETTINGS)) == CUTS
    assert set(CUTS) <= set(rules.historical_controls(SETTINGS))


# -- second independent review (2026-12-18): the cut-offs belong to one task ----------------------------------

def test_every_stored_cut_off_names_the_paper_task():
    assert {r["task"] for r in SETTINGS["cutoffs"]["runs"]} == {"starts_choice"}


def test_a_popqa_view_of_the_same_model_and_k_gets_no_paper_cut_off():
    """PopQA has no calibration of its own: a paper threshold is never read for it."""
    paper = item_of("p-basic")
    paper["model"], paper["k"] = "qwen3-32b", 8                       # a model and K that have a paper calibration
    for p in (pairs := rules.zip_pairs(paper)):
        p["model"] = "qwen3-32b"
    assert not math.isnan(table(paper, pairs)[0]["rule_a_cutoff_new"])
    popqa = {**paper, "task": "popqa", "part": "transfer"}
    popqa_pairs = [{**p, "task": "popqa"} for p in pairs]
    matrix, names, report = rules.pair_indicators(popqa, popqa_pairs, SETTINGS)
    for name in CUTS:
        assert np.isnan(matrix[:, names.index(name)]).all()
        entry = next(r for r in report if r["name"] == name)
        assert entry["state"] == contract.UNAVAILABLE and "no historical calibration" in entry["reason"]
