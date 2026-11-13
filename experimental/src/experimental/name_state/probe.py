"""The classifier of name_state's read, in numpy and torch (scikit-learn is not in the cluster environment): a logistic
probe on a hidden state under cross-validation grouped by author block, and the AUC of any score.

The folds deal the groups (author blocks) to ``n_folds`` folds, the largest first, each to the fold with the fewest
names so far, after a seeded shuffle; a name is never scored by a fit that saw a paper of its author block. The probe
standardises every feature with its training folds' mean and sd and is fit by L-BFGS with an L2 penalty
``l2`` x ||w||^2 / 2 on the summed log loss (scikit-learn's C = 1 / l2). The AUC is the Mann-Whitney statistic: the
probability that a true name scores above a made-up one, ties half; NaN when one kind is missing.
(The same rules as CAA's E6 probe in src/elm, which an experiment folder may not import.)
"""

from __future__ import annotations

import numpy as np
import torch

from shared_core.authorship.metrics.nonparametric import average_ranks


def group_folds(groups, n_folds: int, seed: int) -> np.ndarray:
    """The fold (0 .. n_folds - 1) of every item; items of one group share a fold."""
    groups = np.asarray(groups)
    ids, counts = np.unique(groups, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(ids))
    order = order[np.argsort(-counts[order], kind="stable")]
    sizes, fold_of = np.zeros(n_folds, dtype=int), {}
    for i in order:
        f = int(np.argmin(sizes))
        fold_of[ids[i]] = f
        sizes[f] += counts[i]
    return np.array([fold_of[g] for g in groups])


def auc(scores, labels) -> float:
    """P(a true item scores above a false one), ties half; NaN without both kinds."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    n1, n0 = int(labels.sum()), int((~labels).sum())
    if not n1 or not n0:
        return float("nan")
    return float((average_ranks(scores)[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_logistic(X: torch.Tensor, y: torch.Tensor, l2: float, iters: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(w, b)`` minimising the summed log loss + l2 ||w||^2 / 2 (L-BFGS, strong Wolfe line search), on X's device."""
    w = torch.zeros(X.shape[1], dtype=X.dtype, device=X.device, requires_grad=True)
    b = torch.zeros(1, dtype=X.dtype, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y, reduction="sum") + l2 * (w @ w) / 2
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def out_of_fold_scores(X: torch.Tensor, ys: list[np.ndarray], folds: np.ndarray, l2: float, iters: int) -> list[np.ndarray]:
    """For each labelling of ``ys`` (the real one, then label shuffles) the probe's score of every item from the fit
    that did not see its fold. ``X`` is ``[items, d]`` float32 on the device the fits run on; the labellings share each
    fold's standardisation."""
    outs = [np.full(X.shape[0], np.nan) for _ in ys]
    for f in np.unique(folds):
        test = torch.as_tensor(folds == f, device=X.device)
        mean, sd = X[~test].mean(0), X[~test].std(0)
        sd = torch.where(sd > 0, sd, torch.ones_like(sd))
        train, held = (X[~test] - mean) / sd, (X[test] - mean) / sd
        for out, y in zip(outs, ys):
            y_t = torch.as_tensor(np.asarray(y, dtype=np.float32), device=X.device)
            w, b = fit_logistic(train, y_t[~test], l2, iters)
            out[folds == f] = (held @ w + b).cpu().numpy()
    return outs


def shuffled_within(y: np.ndarray, groups, rng: np.random.Generator) -> np.ndarray:
    """The labels permuted within each group (a paper keeps its count of each kind)."""
    y, groups, out = np.asarray(y), np.asarray(groups), np.array(y, copy=True)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        out[idx] = y[rng.permutation(idx)]
    return out


def bootstrap_auc(scores, labels, units, n_boot: int, seed: int, level: float = 0.95) -> tuple[float, float]:
    """A percentile interval of the AUC, resampling whole units (papers) with replacement."""
    scores, labels, units = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool), np.asarray(units)
    ids, inverse = np.unique(units, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(ids))]
    rng, values = np.random.default_rng(seed), []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        values.append(auc(scores[idx], labels[idx]))
    values = np.array(values)
    values = values[~np.isnan(values)]
    if not len(values):
        return float("nan"), float("nan")
    return float(np.quantile(values, (1 - level) / 2)), float(np.quantile(values, 1 - (1 - level) / 2))
