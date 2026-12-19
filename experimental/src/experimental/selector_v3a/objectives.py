"""Separated learning objectives (delta_m, delta_recall, 3-class gain/loss) with sample weights & schema checks."""

from __future__ import annotations

import math

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import features, proposals
from .evaluation import score_policy_fast
from .weights import kish_effective_n

OBJECTIVES = ("delta_m", "delta_recall", "gain_loss_cls")


def _select_target(y_m: np.ndarray, y_rec: np.ndarray, y_cls: np.ndarray, objective: str) -> np.ndarray:
    if objective == "delta_m":
        return np.asarray(y_m, dtype=np.float64)
    if objective == "delta_recall":
        return np.asarray(y_rec, dtype=np.float64)
    if objective == "gain_loss_cls":
        return np.asarray(y_cls, dtype=int)
    raise ValueError(f"unknown objective {objective!r}")


def _make_estimator(objective: str, estimator: str, mono_cst: list[int] | None, seed: int, alpha: float = 10.0):
    if objective in ("delta_m", "delta_recall"):
        if estimator == "ridge":
            return Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=float(alpha)))])
        if estimator == "ridge_cv_legacy_v2":
            # Legacy V2 reproduction only; never use ungrouped GCV RidgeCV for pooled/joint V3 training.
            return Pipeline([("scaler", StandardScaler()), ("reg", RidgeCV(alphas=np.array([0.1, 1.0, 10.0, 100.0, 1000.0])))])
        if estimator == "hgb":
            return HistGradientBoostingRegressor(
                max_depth=4, max_leaf_nodes=15, min_samples_leaf=20,
                learning_rate=0.05, max_iter=150, l2_regularization=1.0,
                monotonic_cst=mono_cst, random_state=seed,
            )
    elif objective == "gain_loss_cls":
        if estimator == "logistic":
            return Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
            ])
        if estimator == "hgb":
            return HistGradientBoostingClassifier(
                max_depth=4, max_leaf_nodes=15, min_samples_leaf=20,
                learning_rate=0.05, max_iter=150, l2_regularization=1.0, random_state=seed,
            )
    raise ValueError(f"unsupported (objective={objective!r}, estimator={estimator!r})")


def _fit_with_weight(model, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None) -> None:
    if sample_weight is None:
        model.fit(X, y)
        return
    w = np.asarray(sample_weight, dtype=np.float64)
    if isinstance(model, Pipeline):
        step_name = model.steps[-1][0]
        model.fit(X, y, **{f"{step_name}__sample_weight": w})
    else:
        model.fit(X, y, sample_weight=w)


def fit_objective(X: np.ndarray, y_m: np.ndarray, y_rec: np.ndarray, y_cls: np.ndarray,
                  feature_names: tuple[str, ...], objective: str, estimator: str,
                  sample_weight: np.ndarray | None = None, seed: int = 42, use_mono: bool = True,
                  alpha: float = 10.0) -> dict:
    """Fit one separated objective with schema auditing and optional sample weights."""
    audit = features.audit_feature_matrix(X, feature_names)
    y = _select_target(y_m, y_rec, y_cls, objective)
    mono = features.monotonic_constraints(feature_names) if (use_mono and estimator == "hgb" and objective != "gain_loss_cls") else None
    model = _make_estimator(objective, estimator, mono, seed=seed, alpha=alpha)
    _fit_with_weight(model, X, y, sample_weight)
    w_arr = np.ones(X.shape[0], dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    return {
        "model": model,
        "objective": objective,
        "estimator": estimator,
        "alpha": float(alpha) if estimator == "ridge" else None,
        "feature_names": tuple(feature_names),
        "schema_hash": audit["schema_hash"],
        "monotonic_cst": mono,
        "n_rows": int(X.shape[0]),
        "kish_n_eff": kish_effective_n(w_arr),
    }


def predict_objective_utility(fitted: dict, X: np.ndarray, feature_names: tuple[str, ...], lam: float = 1.0) -> np.ndarray:
    """Predict pair utility while hard-failing on feature schema hash mismatch."""
    actual_hash = features.feature_schema_hash(feature_names)
    if actual_hash != fitted["schema_hash"]:
        raise ValueError(f"predict feature schema mismatch: {actual_hash[:12]} != fitted {fitted['schema_hash'][:12]}")
    if X.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    model = fitted["model"]
    if fitted["objective"] in ("delta_m", "delta_recall"):
        return np.asarray(model.predict(X), dtype=np.float64)
    probs = model.predict_proba(X)
    classes = list(model.classes_)
    p_gain = probs[:, classes.index(1)] if 1 in classes else np.zeros(X.shape[0], dtype=np.float64)
    p_loss = probs[:, classes.index(-1)] if -1 in classes else np.zeros(X.shape[0], dtype=np.float64)
    return p_gain - float(lam) * p_loss


def cross_fit_objective(X: np.ndarray, y_m: np.ndarray, y_rec: np.ndarray, y_cls: np.ndarray,
                        feature_names: tuple[str, ...], folds: np.ndarray,
                        objective: str, estimator: str, sample_weight: np.ndarray | None = None,
                        seed: int = 42, lam: float = 1.0, alpha: float = 10.0) -> np.ndarray:
    """Out-of-fold utility predictions under fixed block-grouped folds (scaling fit strictly inside each fold)."""
    out = np.full(X.shape[0], np.nan, dtype=np.float64)
    w_all = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    for f in np.unique(folds):
        te = folds == f
        tr = ~te
        w_tr = None if w_all is None else w_all[tr]
        fitted = fit_objective(
            X[tr], y_m[tr], y_rec[tr], y_cls[tr], feature_names,
            objective=objective, estimator=estimator, sample_weight=w_tr, seed=seed, alpha=alpha,
        )
        out[te] = predict_objective_utility(fitted, X[te], feature_names, lam=lam)
    return out


def select_ridge_alpha_block_cv(X: np.ndarray, y_m: np.ndarray, y_rec: np.ndarray, y_cls: np.ndarray,
                                feature_names: tuple[str, ...], folds: np.ndarray, objective: str,
                                alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0),
                                sample_weight: np.ndarray | None = None, seed: int = 42) -> tuple[float, dict]:
    """Select Ridge alpha via author-block grouped CV with StandardScaler fit strictly inside each fold."""
    alpha_vals = [float(a) for a in alphas]
    if not alpha_vals or any(not math.isfinite(a) or a <= 0.0 for a in alpha_vals):
        raise ValueError(f"invalid alphas grid: {alphas!r}")
    if len(folds) != X.shape[0] or len(np.unique(folds)) < 2:
        raise ValueError("folds must match X rows and contain at least 2 distinct author-block folds")
    y = _select_target(y_m, y_rec, y_cls, objective)
    w = np.ones(X.shape[0], dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    mse_by_alpha: dict[float, float] = {}
    for a in alpha_vals:
        oof = cross_fit_objective(X, y_m, y_rec, y_cls, feature_names, folds, objective, "ridge", sample_weight=sample_weight, seed=seed, alpha=a)
        mse_by_alpha[a] = float(np.average((oof - y) ** 2, weights=w))
    best_alpha = min(alpha_vals, key=lambda a: (mse_by_alpha[a], -a))
    return float(best_alpha), {"selected_alpha": float(best_alpha), "cv_mode": "author_block_grouped_in_fold_scaled", "oof_mse_by_alpha": mse_by_alpha}


def apply_bipartite_outputs(records: list[dict], pairs_per_paper: list[list[dict]],
                            utilities: np.ndarray, tau: float, *, pair_keys: list[tuple] | None = None) -> list[dict]:
    """Solve one-to-one bipartite assignment per paper with strict length, finiteness, and pair-key checks."""
    if len(records) != len(pairs_per_paper):
        raise ValueError(f"records length {len(records)} != pairs_per_paper length {len(pairs_per_paper)}")
    if not math.isfinite(float(tau)):
        raise ValueError(f"non-finite tau={tau!r}")
    u_arr = np.asarray(utilities, dtype=np.float64)
    total_pairs = sum(len(ps) for ps in pairs_per_paper)
    if u_arr.ndim != 1 or len(u_arr) != total_pairs:
        raise ValueError(f"utilities length {len(u_arr)} != total pairs length {total_pairs}")
    if not np.all(np.isfinite(u_arr)):
        raise ValueError("non-finite utility values in apply_bipartite_outputs")
    if pair_keys is not None:
        if len(pair_keys) != total_pairs:
            raise ValueError(f"pair_keys length {len(pair_keys)} != total pairs length {total_pairs}")
        idx = 0
        for rec, pairs in zip(records, pairs_per_paper):
            for p in pairs:
                pk = tuple(pair_keys[idx])
                expected = (rec["paper_id"], int(p["slot"]), int(p["old_opt"]), int(p["new_opt"])) if len(pk) == 4 else (rec["paper_id"], int(p["slot"]), int(p["new_opt"]))
                if pk != expected:
                    raise ValueError(f"pair_key mismatch at {idx}: {pk!r} != {expected!r}")
                idx += 1
    outs, pos = [], 0
    for rec, pairs in zip(records, pairs_per_paper):
        n = len(pairs)
        outs.append(proposals.apply_bipartite_utility(rec, pairs, u_arr[pos:pos + n], tau=tau))
        pos += n
    return outs


def tune_threshold_oof(papers: list[dict], records: list[dict], pairs_per_paper: list[list[dict]],
                       oof_utilities: np.ndarray, tau_grid: list[float],
                       *, pair_keys: list[tuple] | None = None) -> tuple[float, dict]:
    """Select utility threshold tau on build OOF only maximizing paper-level mean Recall."""
    best_key, best_tau, best_s = None, 0.0, {}
    for tau in tau_grid:
        outs = apply_bipartite_outputs(records, pairs_per_paper, oof_utilities, float(tau), pair_keys=pair_keys)
        s = score_policy_fast(papers, outs)
        key = (round(s["recall_pct"], 6), s["net_m"], -s["lost_perfect"], -s["n_edits"])
        if best_key is None or key > best_key:
            best_key, best_tau, best_s = key, float(tau), s
    return best_tau, best_s
