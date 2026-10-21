"""The classifiers of E6's CPU part (no model, no table: tables.py builds the tables from them): how well a reading
separates true from made-up names, as the AUC of a classifier under cross-validation grouped by paper, so a name is
never scored by a fit that saw its own paper.

The folds (``group_folds``): the papers are dealt to ``n_folds`` folds, the largest paper first, each to the fold
with the fewest names so far (the rule of scikit-learn's GroupKFold; the papers are shuffled with ``seed`` first,
so ties do not follow the file order); scikit-learn itself is not in the cluster environment (scripts/cluster/
elm.lock.txt), so the folds, the AUC and the logistic probe are written here with numpy and torch. The AUC
(``auc``) is the Mann-Whitney statistic: the probability that a true name scores above a made-up one, ties half;
NaN when a fold's held-out names are of one kind (``summary`` counts the folds with both).

Two classifiers. The logistic-regression probe (``probe_aucs``) on a feature vector (the d-dimensional hidden state,
or the n_heads attention masses onto the title): every feature standardised with the training folds' mean and sd,
fit by L-BFGS with an L2 penalty ``probe_l2`` x ||w||^2 / 2 on the summed log loss (scikit-learn's C = 1 / probe_l2)
for at most ``probe_iters`` iterations, scored on the held-out fold and on its own training folds (a probe at 1.0
there and at chance held out has memorised its names; d 5,120 > names). Several labellings of the same names (the
real one and the label shuffles of tables.py) share each fold's standardisation, so a shuffle costs one fit per fold,
and each fit is the one a single labelling would get. A single feature (``single_feature_aucs``: a lens reading, a
baseline, one head) needs no fit but a sign, learned on the training folds (the sign that makes their AUC >= 0.5).
Every head alone at every position and layer: ``head_aucs``. The labels permuted within each paper
(``shuffled_labels``: a paper keeps its counts of each kind) give the nulls. Worked example (test_probe.py): 6 papers,
2 names each, the true names' feature 1, the made-up 0 -> AUC 1; shuffled -> about 0.5."""

from __future__ import annotations

import math

import numpy as np
import torch

from ....authorship.metrics.nonparametric import average_ranks
from .measure import LENS_TENSORS

HIDDEN, ATTENTION_HEADS, LENS_LOGP, LENS_RANK, ENTROPY = "hidden", "attention_heads", "lens_logp", "lens_rank", "entropy"
FEATURE_SETS = (HIDDEN, ATTENTION_HEADS, LENS_LOGP, LENS_RANK, ENTROPY)   # the values of e6_auc.csv ``feature_set``
PROBE_SETS = (HIDDEN, ATTENTION_HEADS)                                    # the sets fit by the logistic probe
SINGLE_SETS = {LENS_LOGP: LENS_TENSORS["logp"], LENS_RANK: LENS_TENSORS["rank"], ENTROPY: LENS_TENSORS["entropy"]}   # set -> tensor


# ── folds and the AUC ────────────────────────────────────────────────────────

def group_folds(groups, n_folds: int, seed: int) -> np.ndarray:
    """The fold (0 .. n_folds - 1) of every sample, every sample of one group in one fold (module docstring).
    ValueError with fewer distinct groups than folds (a fold would be empty)."""
    groups = np.asarray(list(groups))
    ids, counts = np.unique(groups, return_counts=True)
    if len(ids) < n_folds:
        raise ValueError(f"{len(ids)} papers cannot fill {n_folds} folds grouped by paper")
    order = np.random.default_rng(seed).permutation(len(ids))
    order = order[np.argsort(-counts[order], kind="stable")]            # the largest first; ties in the shuffled order
    sizes, fold_of = np.zeros(n_folds, dtype=int), {}
    for i in order:
        f = int(np.argmin(sizes))
        fold_of[ids[i]], sizes[f] = f, sizes[f] + counts[i]
    return np.array([fold_of[g] for g in groups], dtype=int)


def auc(scores, labels) -> float:
    """The probability that a positive (label 1) scores above a negative, ties counting half (Mann-Whitney);
    NaN without a positive or without a negative, or when a score is not a number."""
    s, y = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0 or not np.all(np.isfinite(s)):
        return math.nan
    return float((average_ranks(s)[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def summary(aucs) -> tuple[float, float, int]:
    """(mean, sd over the folds with an AUC, how many folds had one); sd NaN with fewer than 2."""
    v = np.asarray([a for a in aucs if not math.isnan(a)], dtype=float)
    return (float(v.mean()) if len(v) else math.nan, float(v.std(ddof=1)) if len(v) > 1 else math.nan, len(v))


def shuffled_labels(y: np.ndarray, paper_ids, rng: np.random.Generator) -> np.ndarray:
    """The labels permuted within each paper (a paper keeps its counts of each kind)."""
    y, paper_ids, out = np.asarray(y), np.asarray(list(paper_ids)), np.array(y, copy=True)
    for pid in np.unique(paper_ids):
        idx = np.flatnonzero(paper_ids == pid)
        out[idx] = y[rng.permutation(idx)]
    return out

# ── the classifiers ──────────────────────────────────────────────────────────

def single_feature_aucs(x, y, folds: np.ndarray) -> tuple[list[float], list[float]]:
    """Per fold: the AUC of one feature on the held-out fold, with the sign learned on the other folds (the sign
    that makes the training AUC >= 0.5; NaN training AUC: +1), and that training AUC after the sign."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=int)
    held_out, train_aucs = [], []
    for f in range(int(folds.max()) + 1):
        train, test = folds != f, folds == f
        a = auc(x[train], y[train])
        sign = -1.0 if (not math.isnan(a) and a < 0.5) else 1.0
        held_out.append(auc(sign * x[test], y[test]))
        train_aucs.append(a if math.isnan(a) else max(a, 1 - a))
    return held_out, train_aucs


def standardise(train: torch.Tensor, test: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Both sets centred and scaled with the training set's mean and sd (a constant feature: sd 1)."""
    mean, sd = train.mean(dim=0), train.std(dim=0, unbiased=False)
    sd = torch.where(sd > 0, sd, torch.ones_like(sd))
    return (train - mean) / sd, (test - mean) / sd


def fit_logistic(X: torch.Tensor, y: torch.Tensor, l2: float, iters: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Logistic regression by L-BFGS: ``(w, b)`` minimising the summed log loss + l2 x ||w||^2 / 2 (module
    docstring), from zero, at most ``iters`` iterations."""
    w = torch.zeros(X.shape[1], dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-6, tolerance_change=1e-9)
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="sum")

    def closure():
        opt.zero_grad()
        loss = loss_fn(X @ w + b, y) + 0.5 * l2 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def probe_aucs_many(X, ys: list, folds: np.ndarray, l2: float, iters: int) -> list[tuple[list[float], list[float]]]:
    """Per labelling of ``ys``: per fold, the AUC on the held-out fold of a logistic probe fit on the other folds
    (features standardised with the training folds' statistics, once per fold for every labelling), and the AUC of the
    same probe on its training folds. A fold with no held-out or no training name gives NaN."""
    X = torch.as_tensor(np.asarray(X, dtype=np.float32))
    ys = [torch.as_tensor(np.asarray(y, dtype=np.float32)) for y in ys]
    out = [([], []) for _ in ys]
    for f in range(int(folds.max()) + 1 if len(folds) else 0):
        train, test = torch.as_tensor(folds != f), torch.as_tensor(folds == f)
        if int(test.sum()) == 0 or int(train.sum()) == 0:
            for held_out, train_aucs in out:
                held_out.append(math.nan)
                train_aucs.append(math.nan)
            continue
        a, b = standardise(X[train], X[test])
        for y, (held_out, train_aucs) in zip(ys, out):
            w, bias = fit_logistic(a, y[train], l2, iters)
            held_out.append(auc((b @ w + bias).numpy(), y[test].numpy()))
            train_aucs.append(auc((a @ w + bias).numpy(), y[train].numpy()))
    return out


def probe_aucs(X, y, folds: np.ndarray, l2: float, iters: int) -> tuple[list[float], list[float]]:
    """``probe_aucs_many`` of one labelling."""
    return probe_aucs_many(X, [y], folds, l2, iters)[0]


def classifier_aucs_many(feature_set: str, X, ys: list, folds: np.ndarray, l2: float, iters: int) -> list[tuple[list[float], list[float]]]:
    """The classifier of a feature set, per labelling of ``ys``: the logistic probe for PROBE_SETS, the signed single
    feature otherwise."""
    if feature_set in PROBE_SETS:
        return probe_aucs_many(X, ys, folds, l2, iters)
    return [single_feature_aucs(X, y, folds) for y in ys]


def features_of(tensors: dict, feature_set: str, k: int, layer: int) -> np.ndarray:
    """The features of one cell: ``[n, d]`` for a probe set at position ``k`` and ``layer``, ``[n]`` for a single one."""
    if feature_set in PROBE_SETS:
        return tensors["hidden" if feature_set == HIDDEN else "attention"][:, k, layer].float().numpy()
    return tensors[SINGLE_SETS[feature_set]][:, layer].float().numpy()


def head_aucs(a: np.ndarray, y: np.ndarray, folds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every head alone (``a`` ``[n, n_positions, n_layers, n_heads]``): the fold-mean AUC, its sd and the folds
    scored, each ``[n_positions, n_layers, n_heads]`` (NaN where no fold scored)."""
    shape = a.shape[1:]
    mean, sd, n = np.full(shape, math.nan), np.full(shape, math.nan), np.zeros(shape, dtype=int)
    for idx in np.ndindex(*shape):
        mean[idx], sd[idx], n[idx] = summary(single_feature_aucs(a[(slice(None), *idx)], y, folds)[0])
    return mean, sd, n
