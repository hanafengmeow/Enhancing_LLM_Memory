"""Unit tests for format_changing.evaluate.contrasts."""

from __future__ import annotations

import math

import pytest

from shared_core.authorship.metrics.answers import matched_gold_indices

from format_changing.evaluate.contrasts import (
    STRUCTURED_FORMATS,
    compute_contrasts,
    contrast_specs,
    multi_format_oracle_union,
    paper_transitions,
    popqa_transitions,
)


def _paper_score(gold: list[str], text: str, finish: str = "stop", recall: float = 0.0, **extra) -> dict:
    return {
        "matched_indices": matched_gold_indices(gold, text, finish),
        "recall": recall,
        **extra,
    }


def test_contrast_specs_paper_separates_scheme_and_single_factor():
    cells = [
        "nl_chat_0", "nl_chat_3", "nl_raw_0", "nl_raw_3",
        "kv_raw_0", "kv_raw_3", "kv_chat_0", "kv_chat_3",
        "json_raw_0", "json_raw_3", "json_chat_0", "json_chat_3",
        "md_table_raw_0", "md_table_raw_3", "md_table_chat_0", "md_table_chat_3",
        "wiki_infobox_raw_0", "wiki_infobox_raw_3", "wiki_infobox_chat_0", "wiki_infobox_chat_3",
        "list3", "list3_bibnames", "bib0", "bib3", "bib3chat",
    ]
    specs = contrast_specs("paper", cells)
    by_id = {s["contrast_id"]: s for s in specs}
    assert len(by_id) == len(specs)

    assert all(s["contrast_kind"] in ("scheme", "single_factor") for s in specs)
    assert STRUCTURED_FORMATS == ("kv", "json", "md_table", "wiki_infobox")

    # Scheme baselines exclude themselves.
    assert "nl_chat_0_minus_nl_chat_0" not in by_id
    assert "nl_chat_3_minus_nl_chat_3" not in by_id
    assert by_id["bib3_minus_nl_chat_0"]["contrast_kind"] == "scheme"
    assert by_id["bib3_minus_nl_chat_0"]["factor"] == "scheme_vs_nl_chat_0"
    assert by_id["bib3_minus_nl_chat_3"]["contrast_kind"] == "scheme"
    assert by_id["bib3_minus_nl_chat_3"]["factor"] == "scheme_vs_nl_chat_3"

    # Paper single-factor bridge and bib shots.
    for cid, factor in (
        ("list3_bibnames_minus_list3", "paper_bridge"),
        ("bib3_minus_list3_bibnames", "paper_bridge"),
        ("bib3_minus_bib0", "shots"),
        ("json_raw_3_minus_json_raw_0", "shots"),
        ("json_chat_3_minus_json_chat_0", "shots"),
        ("kv_raw_3_minus_kv_chat_3", "wrapper"),
        ("md_table_raw_0_minus_md_table_chat_0", "wrapper"),
        ("kv_raw_3_minus_json_raw_3", "format"),
        ("json_raw_3_minus_nl_raw_3", "format"),
    ):
        assert by_id[cid]["contrast_kind"] == "single_factor"
        assert by_id[cid]["factor"] == factor

    # No duplicate reversed format pairs.
    assert "json_raw_3_minus_kv_raw_3" not in by_id


def test_contrast_specs_popqa_and_diag_filters_missing_cells():
    popqa_specs = contrast_specs("popqa", {"nl_chat_0", "json_raw_0", "json_chat_0", "json_raw_3", "nl_raw_0"})
    ids = {s["contrast_id"] for s in popqa_specs}
    assert "json_raw_3_minus_json_raw_0" in ids
    assert "json_raw_0_minus_json_chat_0" in ids
    assert "json_raw_0_minus_nl_raw_0" in ids
    assert "bib3_minus_bib0" not in ids
    assert "list3_bibnames_minus_list3" not in ids
    assert "bib3_minus_nl_chat_3" not in ids

    diag_specs = contrast_specs("popqa_diag_full", ["chat0", "chat3", "bib0", "bib3", "list3"])
    diag_by_id = {s["contrast_id"]: s for s in diag_specs}
    assert diag_by_id["bib3_minus_chat0"]["contrast_kind"] == "scheme"
    assert diag_by_id["bib3_minus_chat0"]["factor"] == "scheme_vs_nl_chat_0"
    assert diag_by_id["bib0_minus_chat3"]["contrast_kind"] == "scheme"
    assert diag_by_id["bib0_minus_chat3"]["factor"] == "scheme_vs_nl_chat_3"
    assert "bib3_minus_bib0" not in diag_by_id
    assert "chat0_minus_chat0" not in diag_by_id
    assert "chat3_minus_chat3" not in diag_by_id


def test_contrast_specs_rejects_unknown_task():
    with pytest.raises(ValueError, match="unknown task"):
        contrast_specs("unknown_task", ["nl_chat_0"])


def test_paper_transitions_duplicate_gold_indices_safe():
    # Paper 1 has duplicate gold string "Wei Wang" at indices 0 and 2.
    gold_dup = ["Wei Wang", "Bo Li", "Wei Wang", "W. Wang"]
    gold_two = ["Alice Smith", "Bob Jones"]
    gold_miss = ["Carol Wu"]

    # Baseline matches [0] ("Wei Wang"), [0] ("Alice Smith"), [] (miss).
    baseline = [
        _paper_score(gold_dup, "Wei Wang"),
        _paper_score(gold_two, "Alice Smith"),
        _paper_score(gold_miss, "Nobody"),
    ]
    # Cell matches [0, 2] ("Wei Wang; W. Wang"), [] (lost Alice), [0] ("Carol Wu").
    cell = [
        _paper_score(gold_dup, "Wei Wang; W. Wang"),
        _paper_score(gold_two, "Nobody"),
        _paper_score(gold_miss, "Carol Wu"),
    ]
    assert baseline[0]["matched_indices"] == [0]
    assert cell[0]["matched_indices"] == [0, 2]

    tr = paper_transitions(cell, baseline, cohort="all", cell="bib3", baseline="nl_chat_0")
    assert tr == {
        "cohort": "all",
        "cell": "bib3",
        "baseline": "nl_chat_0",
        "n": 3,
        "retained_m": 1,
        "recovered_m": 2,
        "lost_m": 1,
        "net_m": 1,
        "union_m": 4,
        "baseline_m": 2,
        "cell_m": 3,
        "greedy_author_retention": pytest.approx(0.5),
        "greedy_author_loss_rate": pytest.approx(0.5),
        "both_hit": 1,
        "paper_gained": 1,
        "paper_lost": 1,
        "neither_hit": 0,
        "oracle_union_any_rate": pytest.approx(1.0),
    }


def test_paper_transitions_zero_baseline_m_returns_none_rates():
    tr = paper_transitions(
        [{"matched_indices": [0]}, {"matched_indices": []}],
        [{"matched_indices": []}, {"matched_indices": []}],
        cohort="c",
        cell="a",
        baseline="b",
    )
    assert tr["baseline_m"] == 0
    assert tr["greedy_author_retention"] is None
    assert tr["greedy_author_loss_rate"] is None
    assert tr["oracle_union_any_rate"] == pytest.approx(0.5)


def test_popqa_transitions_exact_counts_and_rates():
    baseline = [
        {"main_correct": 1},
        {"main_correct": 1},
        {"main_correct": 0},
        {"main_correct": 0},
        {"main_correct": 1},
    ]
    cell = [
        {"main_correct": 1},  # retained
        {"main_correct": 0},  # lost
        {"main_correct": 1},  # recovered
        {"main_correct": 0},  # both_wrong
        {"main_correct": 1},  # retained
    ]
    tr = popqa_transitions(cell, baseline, stratum="author", cell="json_raw_3", baseline="nl_chat_0")
    assert tr == {
        "stratum": "author",
        "cell": "json_raw_3",
        "baseline": "nl_chat_0",
        "n": 5,
        "retained_correct": 2,
        "recovered_correct": 1,
        "lost_correct": 1,
        "both_wrong": 1,
        "net_acc": pytest.approx(0.0),
        "greedy_loss_rate": pytest.approx(1 / 3),
        "oracle_union_acc": pytest.approx(0.8),
    }


def test_multi_format_oracle_union_paper_and_popqa():
    paper_union = multi_format_oracle_union(
        "paper",
        {
            "json_raw_3": [{"matched_indices": [0]}, {"matched_indices": []}, {"matched_indices": [1]}],
            "kv_raw_3": [{"matched_indices": [2]}, {"matched_indices": []}, {"matched_indices": []}],
        },
        [{"matched_indices": [0]}, {"matched_indices": []}, {"matched_indices": []}],
        cohort="masked",
        mask=[True, False, True],
    )
    assert paper_union == {
        "cohort": "masked",
        "n": 2,
        "n_cells": 2,
        "union_m_mean": pytest.approx(1.5),
        "union_any_rate": pytest.approx(1.0),
        "baseline_m_mean": pytest.approx(0.5),
        "baseline_any_rate": pytest.approx(0.5),
    }

    popqa_union = multi_format_oracle_union(
        "popqa",
        {
            "json_raw_3": [{"main_correct": 0}, {"main_correct": 1}, {"main_correct": 0}],
            "kv_raw_3": [{"main_correct": 1}, {"main_correct": 0}, {"main_correct": 0}],
        },
        None,
        cohort="all",
    )
    assert popqa_union == {
        "cohort": "all",
        "n": 3,
        "n_cells": 2,
        "union_acc": pytest.approx(2 / 3),
        "baseline_acc": None,
    }


def test_compute_contrasts_determinism_mask_nan_and_block_clustering():
    # Two clusters: block 0 has 10 positive diffs (+1.0), block 1 has 10 negative diffs (-0.5).
    scores_a = [{"recall": 1.0}] * 10 + [{"recall": 0.0}] * 10 + [{"recall": None}]
    scores_b = [{"recall": 0.0}] * 10 + [{"recall": 0.5}] * 10 + [{"recall": 0.2}]
    scores_a.append({"recall": math.nan})
    scores_b.append({"recall": 0.1})
    scores_by_cell = {"nl_chat_0": scores_b, "json_raw_0": scores_a}

    singleton_blocks = list(range(22))
    clustered_blocks = [0] * 10 + [1] * 10 + [2, 3]

    r1 = compute_contrasts(
        "paper", scores_by_cell, singleton_blocks,
        cohort="all", metrics=("recall",), n_boot=400, seed=42, ci_level=0.95,
    )
    r2 = compute_contrasts(
        "paper", scores_by_cell, singleton_blocks,
        cohort="all", metrics=("recall",), n_boot=400, seed=42, ci_level=0.95,
    )
    rc = compute_contrasts(
        "paper", scores_by_cell, clustered_blocks,
        cohort="all", metrics=("recall",), n_boot=400, seed=42, ci_level=0.95,
    )
    assert r1 == r2
    row_s = r1[0]
    row_c = rc[0]
    assert row_s["n"] == 20
    assert row_s["diff"] == pytest.approx(0.25)
    assert row_c["diff"] == pytest.approx(0.25)
    # Block clustering widens the interval dramatically vs treating rows as independent.
    assert (row_c["ci_high"] - row_c["ci_low"]) > (row_s["ci_high"] - row_s["ci_low"])

    mask = [i < 10 for i in range(22)]
    rm = compute_contrasts(
        "paper", scores_by_cell, clustered_blocks,
        cohort="first_block", mask=mask, metrics=("recall",), n_boot=200, seed=42, ci_level=0.95,
    )
    assert rm[0]["n"] == 10
    assert rm[0]["diff"] == pytest.approx(1.0)
    assert rm[0]["ci_low"] == pytest.approx(1.0)
    assert rm[0]["ci_high"] == pytest.approx(1.0)
