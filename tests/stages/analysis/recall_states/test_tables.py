"""E6's tables (recall_states/tables.py) on a synthetic names table: the three subsets (a repeat and a split_half name
in none of them; pos2plus without position 1; not_retokenised without the flagged rows), every table's columns and
rows, the position confound that pos2plus removes (the worked example: a reading that marks position 1 scores 0.75 on
all names and 0.5 from position 2 on), the null of every maximum (every cell refit per shuffle; a real signal above all
shuffled maxima gets p = 1 / (1 + shuffles)), the baselines, a rerun that repeats itself, no shuffle, and the
common-surname threshold."""

import math

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")

from elm.stages.analysis.recall_states import tables  # noqa: E402
from elm.stages.analysis.recall_states.labels import REPEAT, SPLIT_HALF  # noqa: E402
from elm.stages.analysis.recall_states.measure import READ_AT  # noqa: E402
from elm.stages.analysis.recall_states.names import MADE_UP, TRUE  # noqa: E402
from elm.stages.analysis.recall_states.probe import FEATURE_SETS, HIDDEN, LENS_LOGP, PROBE_SETS  # noqa: E402
from elm.stages.analysis.results import (ALL, E6_AUC_COLUMNS, E6_BASELINE_COLUMNS, E6_HEAD_COLUMNS,  # noqa: E402
                                         E6_MAXIMA_COLUMNS)

N_PAPERS, N_LAYERS, N_HEADS, D = 12, 2, 3, 6
OPTIONS = {"n_folds": 4, "seed": 0, "probe_l2": 1.0, "probe_iters": 50, "n_label_shuffles": 3}


def synthetic():
    """12 papers x 4 names at positions 1-4: true at 1 and 3, made-up at 2 and 4 (true names at position 1 more often,
    as in the real answers); paper p0's rows retokenised; paper p1 also has a repeat and a split_half name (positions
    5, 6). The hidden state's feature 0 at layer 1 and head 1 at layer 1 carry the kind; the lens log p marks
    position 1 only (3 there, 0 elsewhere); everything else is noise."""
    rng = np.random.default_rng(0)
    rows = []
    for p in range(N_PAPERS):
        for i, kind in enumerate((TRUE, MADE_UP, TRUE, MADE_UP, *((REPEAT, SPLIT_HALF) if p == 1 else ()))):
            rows.append({"paper_id": f"p{p}", "name_index": i, "position": i + 1, "kind": kind, "retokenised": int(p == 0),
                         "surname_count": 5 if kind == TRUE else 0})
    table = pd.DataFrame(rows)
    n, y = len(table), (table["kind"] == TRUE).to_numpy().astype(float)
    hidden = rng.normal(size=(n, len(READ_AT), N_LAYERS, D)).astype(np.float32)
    hidden[:, :, 1, 0] += 4.0 * y[:, None]
    attention = rng.uniform(0, 0.2, size=(n, len(READ_AT), N_LAYERS, N_HEADS)).astype(np.float32)
    attention[:, :, 1, 1] += 0.5 * y[:, None]
    pos1 = (table["position"] == 1).to_numpy().astype(np.float32)
    tensors = {"hidden": torch.tensor(hidden).bfloat16(), "attention": torch.tensor(attention).bfloat16(),
               "lens_logp": torch.tensor(np.repeat(3.0 * pos1[:, None], N_LAYERS, axis=1)),
               "lens_rank": torch.tensor(rng.integers(1, 50, size=(n, N_LAYERS)), dtype=torch.int32),
               "entropy": torch.tensor(rng.normal(size=(n, N_LAYERS)), dtype=torch.float32)}
    return table, tensors


def test_the_subsets():
    table, _ = synthetic()
    assert len(table) == 50
    assert tables.subset_rows(table, ALL).sum() == 48                                   # the repeat and the split_half out
    pos2 = tables.subset_rows(table, tables.POS2PLUS)
    assert pos2.sum() == 36 and (table.loc[pos2, "position"] >= 2).all()
    assert tables.subset_rows(table, tables.NOT_RETOKENISED).sum() == 44                # p0's 4 names out
    assert not table.loc[tables.subset_rows(table, ALL), "kind"].isin((REPEAT, SPLIT_HALF)).any()
    with pytest.raises(ValueError, match="unknown E6 subset"):
        tables.subset_rows(table, "pos3plus")
    assert tables.SUBSETS == (ALL, tables.POS2PLUS, tables.NOT_RETOKENISED) and tables.SWEEP_SUBSETS == (ALL, tables.POS2PLUS)


def test_the_tables_their_rows_and_the_position_confound():
    table, tensors = synthetic()
    out, checks = tables.probe_tables(table, tensors, OPTIONS, min_count=5)
    assert set(out) == {"auc", "heads", "baselines", "maxima"}
    auc, heads, base, maxima = out["auc"], out["heads"], out["baselines"], out["maxima"]
    assert list(auc.columns) == list(E6_AUC_COLUMNS) and list(heads.columns) == list(E6_HEAD_COLUMNS)
    assert list(base.columns) == list(E6_BASELINE_COLUMNS) and list(maxima.columns) == list(E6_MAXIMA_COLUMNS)
    per_subset = len(READ_AT) * N_LAYERS * len(PROBE_SETS) + N_LAYERS * (len(FEATURE_SETS) - len(PROBE_SETS))
    assert auc["subset"].tolist() == [s for s in tables.SUBSETS for _ in range(per_subset)]
    assert checks["n_by_subset"] == {ALL: {"n_names": 48, "n_true": 24, "n_made_up": 24, "n_papers": 12},
                                     tables.POS2PLUS: {"n_names": 36, "n_true": 12, "n_made_up": 24, "n_papers": 12},
                                     tables.NOT_RETOKENISED: {"n_names": 44, "n_true": 22, "n_made_up": 22, "n_papers": 11}}
    assert sum(checks["n_names_per_fold"]) == 48 and len(checks["n_names_per_fold"]) == OPTIONS["n_folds"]
    # the worked example: the lens marks position 1 -> 0.75 on all names (half the true names are at position 1), exactly
    # 0.5 from position 2 on (every name ties)
    lens = auc[auc["feature_set"] == LENS_LOGP].set_index(["subset", "layer"])["auc_mean"]
    assert lens[(ALL, 0)] == pytest.approx(0.75) and lens[(tables.POS2PLUS, 0)] == pytest.approx(0.5)
    position = base.set_index(["subset", "feature"])["auc_mean"]
    assert position[(ALL, tables.POSITION_BASELINE)] == pytest.approx(0.75)           # true at 1, 3; made-up at 2, 4
    assert position[(tables.POS2PLUS, tables.POSITION_BASELINE)] == pytest.approx(0.5)  # true at 3; made-up at 2, 4
    assert position[(ALL, tables.SURNAME_BASELINE)] == 1.0 and base["subset"].tolist() == [s for s in tables.SUBSETS for _ in range(3)]
    # the signal at layer 1 in every subset; the shuffled AUC of a cell only where the subset was swept
    hidden = auc[(auc["feature_set"] == HIDDEN) & (auc["layer"] == 1)]
    assert (hidden["auc_mean"] > 0.95).all() and (hidden["n_features"] == D).all()
    swept = auc["subset"].isin(tables.SWEEP_SUBSETS)
    assert auc.loc[swept, "auc_shuffled"].notna().all() and auc.loc[~swept, "auc_shuffled"].isna().all()
    assert (auc.loc[swept & (auc["feature_set"] == HIDDEN), "auc_shuffled"].between(0.15, 0.85)).all()
    # the heads: ranked within each subset; head 1 at layer 1 first
    assert len(heads) == 3 * len(READ_AT) * N_LAYERS * N_HEADS
    for subset, part in heads.groupby("subset", sort=False):
        assert part["rank"].tolist() == list(range(1, len(part) + 1)) and part["auc_mean"].is_monotonic_decreasing
        assert part.iloc[0]["head"] == 1 and part.iloc[0]["layer"] == 1 and part.iloc[0]["true_mean"] > part.iloc[0]["made_up_mean"]


def test_the_null_of_every_maximum():
    table, tensors = synthetic()
    out, _ = tables.probe_tables(table, tensors, OPTIONS, min_count=5)
    auc, maxima = out["auc"], out["maxima"]
    combos = len(PROBE_SETS) * len(READ_AT) + len(FEATURE_SETS) - len(PROBE_SETS)
    assert len(maxima) == len(tables.SUBSETS) * (combos + 1)
    m = maxima.set_index(["subset", "feature_set", "read_at"])
    for subset in tables.SUBSETS:
        for read_at in READ_AT:
            r = m.loc[(subset, HIDDEN, read_at)]
            cells = auc[(auc["subset"] == subset) & (auc["feature_set"] == HIDDEN) & (auc["read_at"] == read_at)]
            assert r["auc_max"] == cells["auc_mean"].max() and r["best_layer"] == 1 and r["n_candidates"] == N_LAYERS
            assert math.isnan(r["best_head"])
            if subset in tables.SWEEP_SUBSETS:
                # every layer refit per shuffle: the mean of the shuffled maxima is at least every cell's mean shuffled AUC
                assert r["n_shuffles"] == OPTIONS["n_label_shuffles"] and r["shuffled_max_mean"] >= cells["auc_shuffled"].max() - 1e-12
                assert r["shuffled_max_max"] < r["auc_max"] and r["n_shuffled_at_or_above"] == 0
                assert r["p_max"] == pytest.approx(1 / (1 + OPTIONS["n_label_shuffles"]))
            else:
                assert r["n_shuffles"] == 0 and math.isnan(r["p_max"]) and math.isnan(r["shuffled_max_mean"])
    head = m.loc[(ALL, tables.SINGLE_HEAD, tables.ANY_POSITION)]
    assert head["n_candidates"] == len(READ_AT) * N_LAYERS * N_HEADS and head["best_head"] == 1 and head["best_layer"] == 1
    assert head["n_shuffles"] == 3 and head["shuffled_max_max"] < head["auc_max"]
    lens = m.loc[(tables.POS2PLUS, LENS_LOGP, "before")]                 # no signal: the real maximum is a tie at 0.5
    assert lens["auc_max"] == pytest.approx(0.5) and lens["n_shuffled_at_or_above"] == 3 and lens["p_max"] == 1.0
    # a rerun repeats every number; no shuffle: no null
    again, _ = tables.probe_tables(table, tensors, OPTIONS, min_count=5)
    for key in out:
        pd.testing.assert_frame_equal(again[key], out[key])
    none, _ = tables.probe_tables(table, tensors, {**OPTIONS, "n_label_shuffles": 0}, min_count=5)
    assert none["auc"]["auc_shuffled"].isna().all() and (none["maxima"]["n_shuffles"] == 0).all()
    assert none["maxima"]["p_max"].isna().all()
    pd.testing.assert_series_equal(none["auc"]["auc_mean"], out["auc"]["auc_mean"])   # the shuffles change no real AUC


def test_an_empty_subset_and_no_name():
    table, tensors = synthetic()
    first = table[table["position"] == 1].reset_index(drop=True)          # no name at position 2 or later
    idx = table.index[table["position"] == 1].to_numpy()
    sub = {k: v[idx] for k, v in tensors.items()}
    out, checks = tables.probe_tables(first, sub, {**OPTIONS, "n_label_shuffles": 1}, min_count=5)
    assert checks["n_by_subset"][tables.POS2PLUS] == {"n_names": 0, "n_true": 0, "n_made_up": 0, "n_papers": 0}
    assert tables.POS2PLUS not in set(out["auc"]["subset"]) and tables.POS2PLUS not in set(out["maxima"]["subset"])
    assert out["auc"].loc[out["auc"]["subset"] == ALL, "auc_mean"].isna().all()   # every name true: no AUC, no error


def test_common_surname_threshold():
    counts = {"smith": 10, "lee": 7, "wu": 7, "park": 2, "x": 1}
    assert tables.common_surname_min_count(counts, 2) == 7 and tables.common_surname_min_count(counts, 3) == 7
    assert tables.common_surname_min_count(counts, 100) == 1 and tables.common_surname_min_count({}, 5) == 0
    assert tables.common_surname_min_count(counts, 0) == 0
