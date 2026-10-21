"""The tables of E6's CPU part, from the relabelled names table (labels.py) and the tensors (measure.py), with the
classifiers of probe.py: per subset of names, the AUC of true vs made-up names of every reading at every read position
and layer, every head alone, the three baselines, and every maximum next to its shuffled-label null.

Subsets (the column ``subset`` of every table; a ``repeat`` or ``split_half`` name is in none): ``all``, every true and
made-up name; ``pos2plus``, the names at list position 2 or later. Why: the first name's "before" token is always the
prompt's last token and its first token has no leading space, while every later name follows "; ", so a probe at
"before" or "first" tells position 1 from the rest at every layer, and true names are at position 1 more often (37% of
the true and 10% of the made-up names of the 2026-10-21 dry run on the known build answers); a within-paper label
shuffle keeps that link broken in the null too, so only pos2plus is free of it. ``not_retokenised``, the names of the
rows whose re-tokenised answer has the filter run's token count (``retokenised`` 0): their first token is the one the
model wrote.

Per subset (``auc_table``, E6_AUC_COLUMNS), per read position and layer: ``hidden`` (the logistic probe on the hidden
state), ``attention_heads`` (the probe on the n_heads masses onto the title), and at ``before`` the single features
``lens_logp``, ``lens_rank`` (the logit lens of the name's first token) and ``entropy`` (the lens distribution's);
every head alone (E6_HEAD_COLUMNS, ranked within the subset; the means of the raw mass per kind next to it); the three
baselines a reading must beat (E6_BASELINE_COLUMNS): the name's position in the list, whether its surname (counted
over the other papers) is among the ``n_common_surnames`` most common surnames of the true authors of all papers
(``common_surname_min_count``: the count of the N-th most common surname; a surname with at least that count is
common), and the model's next-token entropy before the name (the last layer's lens entropy).

The nulls of the maxima (code.md): for the subsets of SWEEP_SUBSETS, each of the ``n_label_shuffles`` shuffles permutes
the labels within each paper (the folds unchanged) and refits EVERY cell (every layer of every feature set at every
position) and every head; per shuffle the maximum over the layers of each feature set and position, and over every
head, position and layer, is kept (``maxima_table``, E6_MAXIMA_COLUMNS: the real maximum, the mean and the maximum of
the shuffled maxima, p = (1 + shuffles at or above the real maximum) / (1 + shuffles)); a cell's ``auc_shuffled`` is
the mean of its own shuffled AUCs. ``not_retokenised`` differs from ``all`` by a few rows (5 of 259 answers in the dry
run): its real tables say whether they matter, without a sweep. The subsets and the sweep are fixed here, not in the
experiment file: a new grid key would change the settings of the run whose states are stored, and --cpu-only would be
refused. CPU time (estimate, 4 threads): one 5-fold hidden probe 0.6-1.0 s at 1,617 names x 5,120 dims (measured on
random data, laptop; 0.8 s measured by the review of 2026-10-21), so a full table of 64 layers x 3 positions is about
3 minutes and the whole CPU part, 2 subsets x (1 + 5) tables + 1, about 30-40 minutes. Worked example (test_tables.py):
12 papers, a feature that carries the kind -> every AUC near 1, the shuffled maxima near 0.5 and p = 1 / (1 + shuffles);
position 1 carries the kind -> ``all`` near 1, ``pos2plus`` near 0.5."""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch

from ..results import ALL, E6_AUC_COLUMNS, E6_BASELINE_COLUMNS, E6_HEAD_COLUMNS, E6_MAXIMA_COLUMNS
from .labels import PROBED
from .measure import BEFORE, READ_AT
from .names import TRUE
from .probe import (FEATURE_SETS, PROBE_SETS, classifier_aucs_many, features_of, group_folds, head_aucs, shuffled_labels,
                    single_feature_aucs, summary)

POS2PLUS, NOT_RETOKENISED = "pos2plus", "not_retokenised"
SUBSETS = (ALL, POS2PLUS, NOT_RETOKENISED)          # the values of the tables' ``subset``
SWEEP_SUBSETS = (ALL, POS2PLUS)                     # the subsets whose maxima get the shuffled-label null
SINGLE_HEAD, ANY_POSITION = "head", "any"           # e6_maxima.csv: every head alone, over every position
POSITION_BASELINE, SURNAME_BASELINE, ENTROPY_BASELINE = "position", "common_surname", "entropy_last_layer"
BASELINES = (POSITION_BASELINE, SURNAME_BASELINE, ENTROPY_BASELINE)       # the values of e6_baselines.csv ``feature``


def labels_of(table: pd.DataFrame) -> np.ndarray:
    """1 for a true name, 0 for any other."""
    return (table["kind"] == TRUE).to_numpy().astype(int)


def subset_rows(table: pd.DataFrame, subset: str) -> np.ndarray:
    """The rows of a subset (module docstring) as a boolean mask over the names table."""
    probed = table["kind"].isin(PROBED).to_numpy()
    if subset == ALL:
        return probed
    if subset == POS2PLUS:
        return probed & (table["position"].astype(int) >= 2).to_numpy()
    if subset == NOT_RETOKENISED:
        return probed & (table["retokenised"].astype(int) == 0).to_numpy()
    raise ValueError(f"unknown E6 subset {subset!r}: one of {SUBSETS}")


def common_surname_min_count(counts, n_common: int) -> int:
    """The count of the N-th most common surname (``counts``: surname -> true authors with it, every surname of
    the data): a surname with at least this many is "common". 0 when there is no surname (nothing is common
    then: the flag needs a count above 0)."""
    values = sorted(counts.values(), reverse=True)
    return int(values[min(n_common, len(values)) - 1]) if values and n_common > 0 else 0


def _mean_or_nan(values) -> float:
    v = [x for x in values if not math.isnan(x)]
    return float(np.mean(v)) if v else math.nan


def _max_or_nan(values) -> float:
    v = [x for x in values if not math.isnan(x)]
    return float(max(v)) if v else math.nan

# ── the tables ───────────────────────────────────────────────────────────────

def auc_table(tensors: dict, plan: dict, l2: float, iters: int, n_folds: int) -> tuple[pd.DataFrame, dict]:
    """E6_AUC_COLUMNS for every subset of ``plan`` (subset -> (rows, labellings, folds); labelling 0 is the real one,
    the others the shuffles), and per subset the shuffled fold-mean AUCs ``[n_shuffles, n_rows]`` in the table's
    row order of that subset (for ``maxima_table``). The cells are read once and scored for every subset."""
    out = {s: [] for s in plan}
    shuffled = {s: [] for s in plan}
    n_layers = int(tensors["hidden"].shape[2]) if tensors["hidden"].dim() == 4 else 0
    started = time.time()
    for k, read_at in enumerate(READ_AT):
        for layer in range(n_layers):
            for name in (FEATURE_SETS if read_at == BEFORE else PROBE_SETS):
                X_all = features_of(tensors, name, k, layer)
                for subset, (rows, ys, folds) in plan.items():
                    X = X_all[rows]
                    results = classifier_aucs_many(name, X, ys, folds, l2, iters)
                    m, sd, n = summary(results[0][0])
                    means = [summary(held_out)[0] for held_out, _ in results[1:]]
                    out[subset].append({"subset": subset, "read_at": read_at, "layer": layer, "feature_set": name,
                                        "n_features": X.shape[1] if X.ndim == 2 else 1, "auc_mean": m, "auc_sd": sd,
                                        "auc_train_mean": summary(results[0][1])[0], "auc_shuffled": _mean_or_nan(means),
                                        "n_folds": n_folds, "n_folds_scored": n})
                    shuffled[subset].append(means)
            if layer % 16 == 15 or layer == n_layers - 1:
                print(f"[analysis] E6: read position {read_at}, layers 0-{layer} scored ({time.time() - started:.0f} s)", flush=True)
    table = pd.DataFrame([r for s in SUBSETS if s in out for r in out[s]], columns=list(E6_AUC_COLUMNS))
    return table, {s: np.array(v, dtype=float).T.reshape(len(plan[s][1]) - 1, len(v)) for s, v in shuffled.items()}


def heads_table(attention: torch.Tensor, plan: dict, y_of: dict) -> tuple[pd.DataFrame, dict]:
    """E6_HEAD_COLUMNS: per subset, every head alone at every position and layer, ranked by its AUC (1 = the best;
    ties by position, layer, head), with the mean mass of the true and of the made-up names; and per subset the
    shuffled maxima (per shuffle, the highest fold-mean AUC over every head, position and layer)."""
    a_all = attention.float().numpy() if attention.dim() == 4 else None
    parts, maxima = [], {}
    for subset in [s for s in SUBSETS if s in plan]:
        rows, ys, folds = plan[subset]
        a = a_all[rows] if a_all is not None else np.zeros((int(rows.sum()), len(READ_AT), 0, 0))
        mean, sd, n = head_aucs(a, ys[0], folds)
        y = y_of[subset]
        pos, neg = y == 1, y == 0
        t = pd.DataFrame([{"subset": subset, "read_at": READ_AT[k], "layer": L, "head": h, "auc_mean": mean[k, L, h],
                           "auc_sd": sd[k, L, h], "n_folds_scored": int(n[k, L, h]),
                           "true_mean": float(a[pos, k, L, h].mean()) if pos.any() else math.nan,
                           "made_up_mean": float(a[neg, k, L, h].mean()) if neg.any() else math.nan}
                          for k, L, h in np.ndindex(*a.shape[1:])], columns=[c for c in E6_HEAD_COLUMNS if c != "rank"])
        t = t.sort_values(["auc_mean"], ascending=False, kind="stable", na_position="last").reset_index(drop=True)
        t.insert(1, "rank", np.arange(1, len(t) + 1))
        parts.append(t[list(E6_HEAD_COLUMNS)])
        maxima[subset] = [_max_or_nan(head_aucs(a, ys_, folds)[0].ravel()) if a.size else math.nan for ys_ in ys[1:]]
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(E6_HEAD_COLUMNS))), maxima


def baselines_table(table: pd.DataFrame, tensors: dict, plan: dict, y_of: dict, min_count: int, n_folds: int) -> pd.DataFrame:
    """E6_BASELINE_COLUMNS: per subset, the three baselines (module docstring), each a single feature with a learned sign."""
    surnames = table["surname_count"].astype(int)
    common = ((surnames >= min_count) & (surnames > 0)).to_numpy().astype(float) if min_count > 0 else np.zeros(len(table))
    entropy = tensors["entropy"][:, -1].float().numpy() if len(table) else np.zeros(0)
    rows = []
    for subset in [s for s in SUBSETS if s in plan]:
        mask, _, folds = plan[subset]
        y = y_of[subset]
        features = {POSITION_BASELINE: table["position"].to_numpy().astype(float)[mask], SURNAME_BASELINE: common[mask],
                    ENTROPY_BASELINE: entropy[mask]}
        for name, x in features.items():
            held_out, train_aucs = single_feature_aucs(x, y, folds) if len(x) else ([], [])
            m, sd, n = summary(held_out)
            rows.append({"subset": subset, "feature": name, "n_features": 1, "auc_mean": m, "auc_sd": sd,
                         "auc_train_mean": summary(train_aucs)[0], "n_folds": n_folds,
                         "n_folds_scored": n, "true_mean": float(x[y == 1].mean()) if (y == 1).any() else math.nan,
                         "made_up_mean": float(x[y == 0].mean()) if (y == 0).any() else math.nan})
    return pd.DataFrame(rows, columns=list(E6_BASELINE_COLUMNS))


def _maximum_row(subset: str, feature_set: str, read_at: str, n_candidates: int, real: float, best_layer, best_head,
                 shuffled_maxima: list[float]) -> dict:
    finite = [v for v in shuffled_maxima if not math.isnan(v)]
    above = sum(v >= real for v in finite) if not math.isnan(real) else 0
    return {"subset": subset, "feature_set": feature_set, "read_at": read_at, "n_candidates": n_candidates, "best_layer": best_layer,
            "best_head": best_head, "auc_max": real, "n_shuffles": len(finite), "shuffled_max_mean": _mean_or_nan(finite),
            "shuffled_max_max": _max_or_nan(finite), "n_shuffled_at_or_above": above,
            "p_max": (1 + above) / (1 + len(finite)) if finite and not math.isnan(real) else math.nan}


def maxima_table(aucs: pd.DataFrame, shuffled: dict, heads: pd.DataFrame, heads_maxima: dict) -> pd.DataFrame:
    """E6_MAXIMA_COLUMNS: per subset, feature set and read position the maximum over the layers of the real fold-mean
    AUC and of each shuffle's (``shuffled``: per subset ``[n_shuffles, rows of that subset in aucs]``), and per subset
    the best head over every position and layer next to each shuffle's best head (``heads_maxima``)."""
    rows = []
    for subset in [s for s in SUBSETS if s in shuffled]:
        part = aucs[aucs["subset"] == subset].reset_index(drop=True)
        sh = shuffled[subset]
        for (name, read_at), cells in part.groupby(["feature_set", "read_at"], sort=False):
            idx = cells.index.to_numpy()
            values = cells["auc_mean"].to_numpy(dtype=float)
            best = int(np.nanargmax(values)) if np.isfinite(values).any() else None
            real = float(values[best]) if best is not None else math.nan
            maxima = [_max_or_nan(sh[s, idx]) for s in range(sh.shape[0])]
            rows.append(_maximum_row(subset, name, read_at, len(idx), real, int(cells["layer"].iloc[best]) if best is not None else math.nan,
                                     math.nan, maxima))
        h = heads[heads["subset"] == subset]
        top = h.dropna(subset=["auc_mean"])
        rows.append(_maximum_row(subset, SINGLE_HEAD, ANY_POSITION, len(h), float(top["auc_mean"].iloc[0]) if len(top) else math.nan,
                                 int(top["layer"].iloc[0]) if len(top) else math.nan, int(top["head"].iloc[0]) if len(top) else math.nan,
                                 heads_maxima.get(subset, [])))
    return pd.DataFrame(rows, columns=list(E6_MAXIMA_COLUMNS))


def probe_tables(table: pd.DataFrame, tensors: dict, options: dict, min_count: int) -> tuple[dict[str, pd.DataFrame], dict]:
    """The four tables of the CPU part (keyed ``auc``, ``heads``, ``baselines``, ``maxima``) from the relabelled names
    table and the tensors with the run's options (``n_folds``, ``seed``, ``probe_l2``, ``probe_iters``,
    ``n_label_shuffles``) and the common-surname threshold, and the checks: ``n_names_per_fold`` (subset all) and
    ``n_by_subset`` (per subset its names, true and made-up names and papers). The folds are dealt once over the
    names of ``all`` and kept in every subset; the shuffles of subset i draw from (``seed``, i), so a rerun repeats them."""
    n_folds, seed, n_shuffles = int(options["n_folds"]), int(options["seed"]), int(options["n_label_shuffles"])
    l2, iters = float(options["probe_l2"]), int(options["probe_iters"])
    torch.manual_seed(seed)
    y_all = labels_of(table)
    paper_ids = table["paper_id"].to_numpy()
    in_all = subset_rows(table, ALL)
    folds_all = np.full(len(table), -1, dtype=int)
    if in_all.any():
        folds_all[in_all] = group_folds(paper_ids[in_all], n_folds, seed)
    plan, y_of, sizes = {}, {}, {}
    for i, subset in enumerate(SUBSETS):
        rows = subset_rows(table, subset)
        y = y_all[rows]
        sizes[subset] = {"n_names": int(rows.sum()), "n_true": int(y.sum()), "n_made_up": int((y == 0).sum()),
                         "n_papers": int(len(set(paper_ids[rows])))}
        if not rows.any():
            continue
        rng = np.random.default_rng([seed, i])
        shuffles = [shuffled_labels(y, paper_ids[rows], rng) for _ in range(n_shuffles)] if subset in SWEEP_SUBSETS else []
        plan[subset], y_of[subset] = (rows, [y, *shuffles], folds_all[rows]), y
    print(f"[analysis] E6: CPU part on {torch.get_num_threads()} threads; subsets {sizes}; {n_shuffles} label shuffles for "
          f"{', '.join(SWEEP_SUBSETS)}", flush=True)
    aucs, shuffled = auc_table(tensors, plan, l2, iters, n_folds)
    heads, heads_maxima = heads_table(tensors["attention"], plan, y_of)
    tables = {"auc": aucs, "heads": heads, "baselines": baselines_table(table, tensors, plan, y_of, min_count, n_folds),
              "maxima": maxima_table(aucs, shuffled, heads, heads_maxima)}
    checks = {"n_names_per_fold": [int((folds_all[in_all] == f).sum()) for f in range(n_folds)] if in_all.any() else [],
              "n_by_subset": sizes}
    return tables, checks
