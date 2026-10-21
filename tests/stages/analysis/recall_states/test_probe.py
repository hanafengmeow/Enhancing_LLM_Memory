"""E6's CPU part (recall_states/probe.py): folds grouped by paper, the AUC (a hand example, ties, one class), a
separable synthetic case (AUC near 1) and a shuffled one (near 0.5) for the single features and the logistic probe
with their training-fold AUC, the AUC table with the shuffled-label AUC at the best layer, the ranked heads with the
shuffled-label null of their maximum, the three baselines, and the common-surname threshold."""

import math

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")

from elm.stages.analysis.recall_states import probe  # noqa: E402
from elm.stages.analysis.recall_states.measure import READ_AT  # noqa: E402
from elm.stages.analysis.recall_states.names import MADE_UP, TRUE  # noqa: E402
from elm.stages.analysis.results import E6_AUC_COLUMNS, E6_BASELINE_COLUMNS, E6_HEAD_COLUMNS  # noqa: E402

N_PAPERS, N_LAYERS, N_HEADS, D = 12, 2, 3, 6
OPTIONS = {"n_folds": 4, "seed": 0, "probe_l2": 1.0, "probe_iters": 50, "n_label_shuffles": 2}


def synthetic(separable: bool, seed: int = 0):
    """12 papers x 4 names (2 true, 2 made-up, the kinds' positions alternating between papers): a hidden feature, a
    head and the lens carry the kind when ``separable`` (plus noise), nothing but noise otherwise."""
    rng = np.random.default_rng(seed)
    rows, y = [], []
    for p in range(N_PAPERS):
        kinds = (TRUE, MADE_UP, TRUE, MADE_UP) if p % 2 == 0 else (MADE_UP, TRUE, MADE_UP, TRUE)   # the position carries no kind
        for i, kind in enumerate(kinds):
            rows.append({"paper_id": f"p{p}", "name_index": i, "kind": kind, "position": i + 1, "surname_count": 5 if kind == TRUE else 0})
            y.append(int(kind == TRUE))
    table = pd.DataFrame(rows)
    n, y = len(table), np.array(y)
    signal = (y[:, None, None, None] * 4.0 if separable else 0.0)
    hidden = rng.normal(size=(n, len(READ_AT), N_LAYERS, D)).astype(np.float32)
    hidden[:, :, :, 0] += signal[:, :, :, 0] if separable else 0.0
    attention = np.clip(rng.uniform(0, 0.2, size=(n, len(READ_AT), N_LAYERS, N_HEADS)) + (signal * 0.2 if separable else 0.0) * np.eye(N_HEADS)[1], 0, 1)
    lens = rng.normal(size=(n, N_LAYERS)) + (y[:, None] * 3.0 if separable else 0.0)
    tensors = {"hidden": torch.tensor(hidden).bfloat16(), "attention": torch.tensor(attention).bfloat16(),
               "lens_logp": torch.tensor(lens, dtype=torch.float32), "lens_rank": torch.tensor(-lens, dtype=torch.float32).round().int(),
               "entropy": torch.tensor(rng.normal(size=(n, N_LAYERS)) + (-y[:, None] * 3.0 if separable else 0.0), dtype=torch.float32)}
    return table, tensors, y


def test_folds_are_grouped_by_paper_and_balanced():
    groups = [f"p{i}" for i in range(6) for _ in range(i + 1)]          # paper sizes 1..6, 21 names
    folds = probe.group_folds(groups, 3, seed=0)
    assert len(folds) == 21 and set(folds) == {0, 1, 2}
    by_paper = {g: set(folds[np.array(groups) == g]) for g in set(groups)}
    assert all(len(s) == 1 for s in by_paper.values())                  # a paper in one fold
    sizes = sorted(np.bincount(folds))
    assert sizes == [7, 7, 7]                                            # the largest first, each to the smallest fold: 6+1, 5+2, 4+3
    assert probe.group_folds(groups, 3, seed=0).tolist() == folds.tolist()
    with pytest.raises(ValueError, match="folds"):
        probe.group_folds(["a", "b"], 3, seed=0)


def test_auc_by_hand_with_ties_and_one_class():
    assert probe.auc([0.9, 0.8, 0.3, 0.1], [1, 1, 0, 0]) == 1.0
    assert probe.auc([0.1, 0.3, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert probe.auc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) == 0.5           # ties count half
    assert probe.auc([0.9, 0.2, 0.3, 0.1], [1, 1, 0, 0]) == pytest.approx(0.75)   # 3 of 4 pairs ordered right
    assert math.isnan(probe.auc([0.1, 0.2], [1, 1])) and math.isnan(probe.auc([float("nan"), 0.2], [1, 0]))
    x = np.random.default_rng(1).integers(0, 5, 200).astype(float)        # many ties (the ranks: test_nonparametric.py)
    y = x > 2
    pairs = [(a > b) + 0.5 * (a == b) for a in x[y] for b in x[~y]]
    assert probe.auc(x, y) == pytest.approx(np.mean(pairs))              # the Mann-Whitney AUC = the share of ordered pairs
    assert probe.summary([0.8, 0.6, math.nan]) == (pytest.approx(0.7), pytest.approx(np.std([0.8, 0.6], ddof=1)), 2)
    assert probe.summary([math.nan])[2] == 0 and math.isnan(probe.summary([])[0])


def test_single_feature_learns_its_sign_on_the_training_folds():
    y = np.array([1, 0] * 8)
    folds = probe.group_folds([f"p{i // 2}" for i in range(16)], 4, seed=1)
    high_is_true = y * 1.0 + np.arange(16) * 0.001
    held_out, train = probe.single_feature_aucs(high_is_true, y, folds)
    assert all(a == 1.0 for a in held_out) and all(a == 1.0 for a in train)
    held_out, train = probe.single_feature_aucs(-high_is_true, y, folds)
    assert all(a == 1.0 for a in held_out) and all(a == 1.0 for a in train)       # the sign is learned; train after the sign
    held_out, train = probe.single_feature_aucs(np.zeros(16) * np.nan, y, folds)
    assert all(math.isnan(a) for a in held_out) and all(math.isnan(a) for a in train)
    _, train = probe.single_feature_aucs(np.random.default_rng(0).normal(size=16), y, folds)
    assert all(a >= 0.5 for a in train)                                   # a training AUC is never below chance after the sign


def test_shuffled_labels_keep_each_papers_counts():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    papers = ["a", "a", "a", "a", "b", "b", "b", "b"]
    rng = np.random.default_rng(0)
    draws = [probe.shuffled_labels(y, papers, rng) for _ in range(20)]
    for s in draws:
        assert s[:4].sum() == 2 and s[4:].sum() == 1 and len(s) == 8      # 2 true in a, 1 in b, always
    assert any(not np.array_equal(s, y) for s in draws)                   # and they do move


def test_a_separable_case_scores_near_one_and_a_shuffled_one_near_half():
    table, tensors, y = synthetic(True)
    folds = probe.group_folds(table["paper_id"].tolist(), OPTIONS["n_folds"], OPTIONS["seed"])
    X = tensors["hidden"][:, 0, 0].float().numpy()
    held_out, train = probe.probe_aucs(X, y, folds, 1.0, 50)
    assert np.nanmean(held_out) > 0.95 and np.nanmean(train) > 0.95
    assert np.nanmean(probe.single_feature_aucs(tensors["lens_logp"][:, 0].numpy(), y, folds)[0]) > 0.95
    rng = np.random.default_rng(3)
    shuffled = rng.permutation(y)
    held_out, train = probe.probe_aucs(X, shuffled, folds, 1.0, 50)
    assert 0.25 < np.nanmean(held_out) < 0.75
    assert np.nanmean(train) > np.nanmean(held_out)                      # 6 features on 36 names: the fit memorises some
    draws = [np.nanmean(probe.probe_aucs(synthetic(False, seed)[1]["hidden"][:, 0, 0].float().numpy(), y, folds, 1.0, 50)[0])
             for seed in range(6)]                                       # one draw of 48 names swings; six average near 0.5
    assert 0.35 < np.mean(draws) < 0.65


def test_the_tables_of_a_separable_case():
    table, tensors, y = synthetic(True)
    tables, folds, null = probe.probe_tables(table, tensors, OPTIONS, min_count=5)
    auc = tables["auc"]
    assert list(auc.columns) == list(E6_AUC_COLUMNS)
    assert set(auc["feature_set"]) == set(probe.FEATURE_SETS) and set(auc["read_at"]) == set(READ_AT)
    assert len(auc) == len(READ_AT) * N_LAYERS * 2 + N_LAYERS * 3            # hidden and heads everywhere; the lens before only
    assert (auc[auc["feature_set"].isin((probe.LENS_LOGP, probe.LENS_RANK, probe.ENTROPY))]["read_at"] == "before").all()
    hidden = auc[auc["feature_set"] == probe.HIDDEN]
    assert (hidden["auc_mean"] > 0.95).all() and (hidden["auc_train_mean"] > 0.95).all()
    assert (hidden["n_features"] == D).all() and (hidden["n_folds"] == 4).all()
    assert (auc[auc["feature_set"] == probe.ATTENTION_HEADS]["n_features"] == N_HEADS).all()
    assert (auc[auc["feature_set"] == probe.LENS_LOGP]["auc_mean"] > 0.95).all()
    assert (auc[auc["feature_set"] == probe.LENS_RANK]["auc_mean"] > 0.95).all()  # the sign is learned: a low rank is true
    # the shuffled-label AUC: at the best layer of each feature set and position only, near chance
    with_null = auc.dropna(subset=["auc_shuffled"])
    assert len(with_null) == 2 * len(READ_AT) + 3 and with_null.groupby(["feature_set", "read_at"]).size().eq(1).all()
    for _, r in with_null.iterrows():
        same = auc[(auc["feature_set"] == r["feature_set"]) & (auc["read_at"] == r["read_at"])]
        assert r["auc_mean"] == same["auc_mean"].max() and 0.2 < r["auc_shuffled"] < 0.8, r.to_dict()
    heads = tables["heads"]
    assert list(heads.columns) == list(E6_HEAD_COLUMNS) and len(heads) == len(READ_AT) * N_LAYERS * N_HEADS
    assert heads["rank"].tolist() == list(range(1, len(heads) + 1)) and heads["auc_mean"].is_monotonic_decreasing
    assert heads.iloc[0]["head"] == 1 and heads.iloc[0]["true_mean"] > heads.iloc[0]["made_up_mean"]
    assert len(null) == OPTIONS["n_label_shuffles"] and all(0.5 <= v < 0.95 for v in null)   # the best of 18 noisy heads
    assert heads.iloc[0]["auc_mean"] > max(null)
    base = tables["baselines"].set_index("feature")
    assert list(tables["baselines"].columns) == list(E6_BASELINE_COLUMNS) and list(base.index) == list(probe.BASELINES)
    assert base.loc[probe.SURNAME_BASELINE, "auc_mean"] == 1.0 == base.loc[probe.SURNAME_BASELINE, "auc_train_mean"]   # true names have a common surname here
    assert base.loc[probe.SURNAME_BASELINE, "true_mean"] == 1.0 and base.loc[probe.SURNAME_BASELINE, "made_up_mean"] == 0.0
    assert base.loc[probe.ENTROPY_BASELINE, "auc_mean"] > 0.95                   # the last layer's entropy
    assert 0.4 < base.loc[probe.POSITION_BASELINE, "auc_mean"] < 0.6             # positions alternate: no signal
    assert sorted(np.bincount(folds)) == [12, 12, 12, 12]
    # the same seed repeats the shuffles; no shuffle: no null
    again, _, null_again = probe.probe_tables(table, tensors, OPTIONS, min_count=5)
    assert null_again == null and again["auc"].equals(auc)
    none, _, no_null = probe.probe_tables(table, tensors, {**OPTIONS, "n_label_shuffles": 0}, min_count=5)
    assert no_null == [] and none["auc"]["auc_shuffled"].isna().all()


def test_common_surname_threshold():
    counts = {"smith": 10, "lee": 7, "wu": 7, "park": 2, "x": 1}
    assert probe.common_surname_min_count(counts, 2) == 7 and probe.common_surname_min_count(counts, 3) == 7
    assert probe.common_surname_min_count(counts, 100) == 1 and probe.common_surname_min_count({}, 5) == 0
    assert probe.common_surname_min_count(counts, 0) == 0
