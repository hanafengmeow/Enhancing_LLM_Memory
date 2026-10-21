"""The CPU part of E6 (no model): how well each reading separates true from made-up names, as the AUC of a
classifier under cross-validation grouped by paper, so a name is never scored by a fit that saw its own paper.

The folds (``group_folds``): the papers are dealt to ``n_folds`` folds, the largest paper first, each to the fold
with the fewest names so far (the rule of scikit-learn's GroupKFold; the papers are shuffled with ``seed`` first,
so ties do not follow the file order); scikit-learn itself is not in the cluster environment (scripts/cluster/
elm.lock.txt), so the folds, the AUC and the logistic probe are written here with numpy and torch. The AUC
(``auc``) is the Mann-Whitney statistic: the probability that a true name scores above a made-up one, ties half;
NaN when a fold's held-out names are of one kind (``n_folds_scored`` counts the folds with both).

Per read position and layer (``auc_table``, results.E6_AUC_COLUMNS): ``hidden``, a logistic-regression probe on the
d-dimensional hidden state, every feature standardised with the training folds' mean and sd, fit by L-BFGS with
an L2 penalty ``probe_l2`` x ||w||^2 / 2 on the summed log loss (scikit-learn's C = 1 / probe_l2) for at most
``probe_iters`` iterations, scored on the held-out fold (``auc_mean``) and on its own training folds
(``auc_train_mean``: a probe at 1.0 there and at chance held out has memorised its names; d 5,120 > names);
``attention_heads``, the same probe on the n_heads attention masses onto the title; and, at the position before the
name, three single features that need no fit but a sign, learned on the training folds (``single_feature_aucs``:
the sign that makes their AUC >= 0.5): ``lens_logp`` and ``lens_rank`` of the name's first token and ``entropy`` of
the lens distribution. Every head alone, every position and layer, goes to ``heads_table`` (E6_HEAD_COLUMNS, ranked
by AUC; the means of the raw mass per kind next to it). The three baselines a reading must beat
(``baselines_table``, E6_BASELINE_COLUMNS): the name's position in the list, whether its surname is among the
``n_common_surnames`` most common surnames of the true authors of all papers (``common_surname_min_count``: the
count of the N-th most common surname; a surname with at least that count is common), and the model's next-token
entropy at the position before the name (the last layer's lens entropy), each a single feature with a learned sign.

The nulls of the maxima (``n_label_shuffles``; code.md): the labels permuted WITHIN each paper (``shuffled_labels``:
a paper keeps its counts of each kind), the folds unchanged. Heads: every single-head AUC again per shuffle, the
maximum kept (``heads_shuffled_max``: the best of 12,288 noisy AUCs is above 0.5 by chance). Probes: refitting all
layers per shuffle would cost 1,920 fits each, so one shuffled-label classifier is fit at the best layer of each
feature set and position only (``shuffled_at_best``, ``auc_shuffled``, the mean over the shuffles): the null of that
cell, while the real maximum was selected over every layer (the run's README says so). Worked example
(test_probe.py): 6 papers, 2 names each, the true names' feature 1, the made-up 0 -> AUC 1; shuffled -> about 0.5."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch

from ....authorship.metrics.nonparametric import average_ranks
from ..results import E6_AUC_COLUMNS, E6_BASELINE_COLUMNS, E6_HEAD_COLUMNS
from .measure import BEFORE, LENS_TENSORS, READ_AT
from .names import TRUE

HIDDEN, ATTENTION_HEADS, LENS_LOGP, LENS_RANK, ENTROPY = "hidden", "attention_heads", "lens_logp", "lens_rank", "entropy"
FEATURE_SETS = (HIDDEN, ATTENTION_HEADS, LENS_LOGP, LENS_RANK, ENTROPY)   # the values of e6_auc.csv ``feature_set``
PROBE_SETS = (HIDDEN, ATTENTION_HEADS)                                    # the sets fit by the logistic probe
SINGLE_SETS = {LENS_LOGP: LENS_TENSORS["logp"], LENS_RANK: LENS_TENSORS["rank"], ENTROPY: LENS_TENSORS["entropy"]}   # set -> tensor
POSITION_BASELINE, SURNAME_BASELINE, ENTROPY_BASELINE = "position", "common_surname", "entropy_last_layer"
BASELINES = (POSITION_BASELINE, SURNAME_BASELINE, ENTROPY_BASELINE)       # the values of e6_baselines.csv ``feature``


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


def probe_aucs(X, y, folds: np.ndarray, l2: float, iters: int) -> tuple[list[float], list[float]]:
    """Per fold: the AUC on the held-out fold of a logistic probe fit on the other folds (features standardised
    with the training folds' statistics), and the AUC of the same probe on its training folds."""
    X = torch.as_tensor(np.asarray(X, dtype=np.float32))
    y = torch.as_tensor(np.asarray(y, dtype=np.float32))
    held_out, train_aucs = [], []
    for f in range(int(folds.max()) + 1):
        train, test = torch.as_tensor(folds != f), torch.as_tensor(folds == f)
        if int(test.sum()) == 0 or int(train.sum()) == 0:
            held_out, train_aucs = [*held_out, math.nan], [*train_aucs, math.nan]
            continue
        a, b = standardise(X[train], X[test])
        w, bias = fit_logistic(a, y[train], l2, iters)
        held_out.append(auc((b @ w + bias).numpy(), y[test].numpy()))
        train_aucs.append(auc((a @ w + bias).numpy(), y[train].numpy()))
    return held_out, train_aucs


def classifier_aucs(feature_set: str, X, y, folds: np.ndarray, l2: float, iters: int) -> tuple[list[float], list[float]]:
    """The classifier of a feature set: the logistic probe for PROBE_SETS, the signed single feature otherwise."""
    return probe_aucs(X, y, folds, l2, iters) if feature_set in PROBE_SETS else single_feature_aucs(X, y, folds)


def features_of(tensors: dict, feature_set: str, k: int, layer: int) -> np.ndarray:
    """The features of one cell: ``[n, d]`` for a probe set at position ``k`` and ``layer``, ``[n]`` for a single one."""
    if feature_set in PROBE_SETS:
        return tensors["hidden" if feature_set == HIDDEN else "attention"][:, k, layer].float().numpy()
    return tensors[SINGLE_SETS[feature_set]][:, layer].float().numpy()

# ── the tables ───────────────────────────────────────────────────────────────

def labels_of(table: pd.DataFrame) -> np.ndarray:
    """1 for a true name, 0 for a made-up one."""
    return (table["kind"] == TRUE).to_numpy().astype(int)


def auc_table(tensors: dict, y: np.ndarray, folds: np.ndarray, l2: float, iters: int) -> pd.DataFrame:
    """E6_AUC_COLUMNS: per read position and layer the probes' AUC (module docstring); ``auc_shuffled`` NaN here
    (``shuffled_at_best`` fills the best cells)."""
    rows = []
    n_folds = int(folds.max()) + 1 if len(folds) else 0
    n_layers = int(tensors["hidden"].shape[2]) if tensors["hidden"].dim() == 4 else 0
    for k, read_at in enumerate(READ_AT):
        for layer in range(n_layers):
            for name in (FEATURE_SETS if read_at == BEFORE else PROBE_SETS):
                X = features_of(tensors, name, k, layer)
                held_out, train_aucs = classifier_aucs(name, X, y, folds, l2, iters)
                m, sd, n = summary(held_out)
                rows.append({"read_at": read_at, "layer": layer, "feature_set": name, "n_features": X.shape[1] if X.ndim == 2 else 1,
                             "auc_mean": m, "auc_sd": sd, "auc_train_mean": summary(train_aucs)[0], "auc_shuffled": math.nan,
                             "n_folds": n_folds, "n_folds_scored": n})
    return pd.DataFrame(rows, columns=list(E6_AUC_COLUMNS))


def shuffled_at_best(table: pd.DataFrame, tensors: dict, y: np.ndarray, paper_ids, folds: np.ndarray, l2: float, iters: int,
                     n_shuffles: int, rng: np.random.Generator) -> pd.DataFrame:
    """``auc_shuffled`` filled at the best layer (the highest ``auc_mean``) of every feature set and position: the
    mean over ``n_shuffles`` within-paper label shuffles of the fold-mean held-out AUC of the same classifier
    (module docstring). NaN stays where there is no best row or no shuffle."""
    table = table.copy()
    if n_shuffles <= 0 or not len(table):
        return table
    for (name, read_at), part in table.groupby(["feature_set", "read_at"], sort=False):
        part = part.dropna(subset=["auc_mean"])
        if part.empty:
            continue
        best = part["auc_mean"].idxmax()
        X = features_of(tensors, name, READ_AT.index(read_at), int(table.at[best, "layer"]))
        means = [summary(classifier_aucs(name, X, shuffled_labels(y, paper_ids, rng), folds, l2, iters)[0])[0] for _ in range(n_shuffles)]
        table.at[best, "auc_shuffled"] = float(np.nanmean(means)) if not all(math.isnan(m) for m in means) else math.nan
    return table


def head_aucs(a: np.ndarray, y: np.ndarray, folds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every head alone (``a`` ``[n, n_positions, n_layers, n_heads]``): the fold-mean AUC, its sd and the folds
    scored, each ``[n_positions, n_layers, n_heads]`` (NaN where no fold scored)."""
    shape = a.shape[1:]
    mean, sd, n = np.full(shape, math.nan), np.full(shape, math.nan), np.zeros(shape, dtype=int)
    for idx in np.ndindex(*shape):
        mean[idx], sd[idx], n[idx] = summary(single_feature_aucs(a[(slice(None), *idx)], y, folds)[0])
    return mean, sd, n


def heads_table(attention: torch.Tensor, y: np.ndarray, folds: np.ndarray) -> pd.DataFrame:
    """E6_HEAD_COLUMNS: every head alone at every position and layer, ranked by its AUC (1 = the best; ties by
    position, layer, head), with the mean mass of the true and of the made-up names."""
    a = attention.float().numpy() if attention.dim() == 4 else np.zeros((len(y), len(READ_AT), 0, 0))
    mean, sd, n = head_aucs(a, y, folds)
    pos, neg = y == 1, y == 0
    rows = [{"read_at": READ_AT[k], "layer": L, "head": h, "auc_mean": mean[k, L, h], "auc_sd": sd[k, L, h], "n_folds_scored": int(n[k, L, h]),
             "true_mean": float(a[pos, k, L, h].mean()) if pos.any() else math.nan,
             "made_up_mean": float(a[neg, k, L, h].mean()) if neg.any() else math.nan} for k, L, h in np.ndindex(*a.shape[1:])]
    t = pd.DataFrame(rows, columns=[c for c in E6_HEAD_COLUMNS if c != "rank"])
    t = t.sort_values(["auc_mean"], ascending=False, kind="stable", na_position="last").reset_index(drop=True)
    t.insert(0, "rank", np.arange(1, len(t) + 1))
    return t[list(E6_HEAD_COLUMNS)]


def heads_shuffled_max(attention: torch.Tensor, y: np.ndarray, paper_ids, folds: np.ndarray, n_shuffles: int,
                       rng: np.random.Generator) -> list[float]:
    """Per within-paper label shuffle, the highest fold-mean AUC among every head, position and layer (the null of
    ``heads_table``'s rank 1); ``[]`` without a shuffle or a name."""
    if n_shuffles <= 0 or attention.dim() != 4 or attention.shape[0] == 0:
        return []
    a = attention.float().numpy()
    return [float(np.nanmax(head_aucs(a, shuffled_labels(y, paper_ids, rng), folds)[0])) for _ in range(n_shuffles)]


def common_surname_min_count(counts, n_common: int) -> int:
    """The count of the N-th most common surname (``counts``: surname -> true authors with it, every surname of
    the data): a surname with at least this many is "common". 0 when there is no surname (nothing is common
    then: the flag needs a count above 0)."""
    values = sorted(counts.values(), reverse=True)
    return int(values[min(n_common, len(values)) - 1]) if values and n_common > 0 else 0



def baselines_table(table: pd.DataFrame, tensors: dict, y: np.ndarray, folds: np.ndarray, min_count: int) -> pd.DataFrame:
    """E6_BASELINE_COLUMNS: the three baselines (module docstring), each a single feature with a learned sign."""
    common = ((table["surname_count"] >= min_count) & (table["surname_count"] > 0)).to_numpy().astype(float) if min_count > 0 \
        else np.zeros(len(table))
    features = {POSITION_BASELINE: table["position"].to_numpy().astype(float), SURNAME_BASELINE: common,
                ENTROPY_BASELINE: tensors["entropy"][:, -1].float().numpy() if len(table) else np.zeros(0)}
    n_folds = int(folds.max()) + 1 if len(folds) else 0
    rows = []
    for name, x in features.items():
        held_out, train_aucs = single_feature_aucs(x, y, folds) if len(x) else ([], [])
        m, sd, n = summary(held_out)
        rows.append({"feature": name, "n_features": 1, "auc_mean": m, "auc_sd": sd, "auc_train_mean": summary(train_aucs)[0],
                     "n_folds": n_folds, "n_folds_scored": n,
                     "true_mean": float(x[y == 1].mean()) if (y == 1).any() else math.nan,
                     "made_up_mean": float(x[y == 0].mean()) if (y == 0).any() else math.nan})
    return pd.DataFrame(rows, columns=list(E6_BASELINE_COLUMNS))


def probe_tables(table: pd.DataFrame, tensors: dict, options: dict, min_count: int) -> tuple[dict[str, pd.DataFrame], np.ndarray, list[float]]:
    """The three tables of the CPU part (keyed ``auc``, ``heads``, ``baselines``), the fold of every name and the
    heads' shuffled maxima (``heads_shuffled_max``), from the names table and the tensors (measure.py) with the
    run's options (``n_folds``, ``seed``, ``probe_l2``, ``probe_iters``, ``n_label_shuffles``) and the common-surname
    threshold. The shuffles draw from ``seed`` too, so a rerun repeats them."""
    y = labels_of(table)
    paper_ids = table["paper_id"].tolist()
    folds = group_folds(paper_ids, int(options["n_folds"]), int(options["seed"])) if len(table) else np.zeros(0, dtype=int)
    torch.manual_seed(int(options["seed"]))
    l2, iters, n_shuffles = float(options["probe_l2"]), int(options["probe_iters"]), int(options["n_label_shuffles"])
    rng = np.random.default_rng(int(options["seed"]))
    aucs = shuffled_at_best(auc_table(tensors, y, folds, l2, iters), tensors, y, paper_ids, folds, l2, iters, n_shuffles, rng)
    tables = {"auc": aucs, "heads": heads_table(tensors["attention"], y, folds),
              "baselines": baselines_table(table, tensors, y, folds, min_count)}
    return tables, folds, heads_shuffled_max(tensors["attention"], y, paper_ids, folds, n_shuffles, rng)
