"""E6's classifiers (recall_states/probe.py): folds grouped by paper, the AUC (a hand example, ties, one class), a
separable synthetic case (AUC near 1) and a shuffled one (near 0.5) for the single features and the logistic probe
with their training-fold AUC, and several labellings fit on shared folds exactly as one alone (the tables:
test_tables.py)."""

import math

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")

from elm.stages.analysis.recall_states import probe  # noqa: E402
from elm.stages.analysis.recall_states.measure import READ_AT  # noqa: E402
from elm.stages.analysis.recall_states.names import MADE_UP, TRUE  # noqa: E402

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


def test_several_labellings_share_the_standardisation_and_get_the_fits_one_alone_would_get():
    """probe_aucs_many fits each labelling (the real one and the shuffles) on the same standardised folds: every
    labelling's AUCs are exactly those of a call of its own, and a single feature takes the same path."""
    table, tensors, y = synthetic(True)
    folds = probe.group_folds(table["paper_id"].tolist(), OPTIONS["n_folds"], OPTIONS["seed"])
    X = tensors["hidden"][:, 0, 1].float().numpy()
    rng = np.random.default_rng(5)
    ys = [y, probe.shuffled_labels(y, table["paper_id"], rng), probe.shuffled_labels(y, table["paper_id"], rng)]
    many = probe.probe_aucs_many(X, ys, folds, 1.0, 50)
    assert len(many) == 3
    for one, yy in zip(many, ys):
        assert one == probe.probe_aucs(X, yy, folds, 1.0, 50)
    lens = tensors["lens_logp"][:, 0].numpy()
    assert probe.classifier_aucs_many(probe.LENS_LOGP, lens, ys, folds, 1.0, 50) == [probe.single_feature_aucs(lens, yy, folds) for yy in ys]
    assert probe.classifier_aucs_many(probe.HIDDEN, X, ys, folds, 1.0, 50) == many
    empty_fold = np.where(folds == 3, 9, folds)                          # fold 3 has no name: its AUCs are NaN, not an error
    held_out, _ = probe.probe_aucs(X, y, empty_fold, 1.0, 50)
    assert len(held_out) == 10 and math.isnan(held_out[3]) and not math.isnan(held_out[0])
