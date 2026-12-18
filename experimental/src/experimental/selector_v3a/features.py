"""Exact V2 58-feature reference (22 base + 19 path + 17 span), monotonic constraints, and feature auditing."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from .contract import FORBIDDEN_FEATURE_TOKENS

BASE_FEATURES = (
    "old_freq_frac", "new_freq_frac", "dfreq_frac",
    "old_a", "new_a", "da",
    "freq_log_ratio", "old_is_singleton", "new_is_singleton",
    "old_p_yes", "new_p_yes", "dp_yes",
    "old_a_z", "new_a_z", "old_a_rank_pct", "new_a_rank_pct",
    "old_freq_rank_pct", "new_freq_rank_pct",
    "pair_rank_frac", "pool_n_options_log", "greedy_n_names", "greedy_present_frac",
)
PATH_FEATURES = (
    "old_has_path", "new_has_path",
    "old_path_prob_sum", "new_path_prob_sum", "d_path_prob_sum",
    "old_path_mean_prob_sum", "new_path_mean_prob_sum", "d_path_mean_prob_sum",
    "old_path_fmean_max", "new_path_fmean_max", "d_path_fmean_max",
    "old_path_fmean_z", "new_path_fmean_z",
    "old_start_rank_min", "new_start_rank_min", "d_start_rank_min",
    "old_first_pos_frac", "new_first_pos_frac", "old_cand0_present",
)
SPAN_FEATURES = (
    "old_has_span", "new_has_span", "both_have_span",
    "old_span_cov_frac", "new_span_cov_frac",
    "old_span_logp_mean_max", "new_span_logp_mean_max", "d_span_logp_mean_max",
    "old_span_logp_z", "new_span_logp_z",
    "old_span_logp_min_max", "new_span_logp_min_max",
    "old_span_first_tok_logp_max", "new_span_first_tok_logp_max", "d_span_first_tok",
    "old_span_minus_path_fmean", "new_span_minus_path_fmean",
)
V2_58_FEATURES = BASE_FEATURES + PATH_FEATURES + SPAN_FEATURES
MONOTONE_POS = {
    "dfreq_frac", "da", "dp_yes",
    "d_path_prob_sum", "d_path_mean_prob_sum", "d_path_fmean_max",
    "d_span_logp_mean_max", "d_span_first_tok",
}
MONOTONE_NEG = {"d_start_rank_min"}


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _rank_pcts(values: list[float]) -> dict[int, float]:
    n = len(values)
    if n <= 1:
        return {0: 0.5} if n == 1 else {}
    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) / (n - 1)
        for idx in range(i, j + 1):
            ranks[order[idx]] = avg_r
        i = j + 1
    return {idx: float(ranks[idx]) for idx in range(n)}


def _zscore_map(opts: list[dict], key: str, flag_key: str) -> dict[int, float]:
    vals = [float(o.get(key, 0.0)) for o in opts if int(o.get(flag_key, 0)) == 1]
    if len(vals) < 2:
        return {int(o["option"]): 0.0 for o in opts}
    mu, sd = float(np.mean(vals)), float(np.std(vals))
    if sd < 1e-6:
        sd = 1.0
    return {
        int(o["option"]): ((float(o.get(key, 0.0)) - mu) / sd) if int(o.get(flag_key, 0)) == 1 else 0.0
        for o in opts
    }


def _pool_context(rec: dict) -> dict:
    opts = rec["options"]
    scores = [float(o["score"]) for o in opts]
    freqs = [float(o["candidates"]) for o in opts]
    mean_a = float(np.mean(scores)) if scores else 0.0
    std_a = float(np.std(scores)) if scores else 1.0
    if std_a < 1e-6:
        std_a = 1.0
    a_ranks, f_ranks = _rank_pcts(scores), _rank_pcts(freqs)
    opt_idx = {int(o["option"]): i for i, o in enumerate(opts)}
    n_inc = len(rec["incumbents"])
    return {
        "k": max(1, int(rec["k"])), "mean_a": mean_a, "std_a": std_a,
        "a_rank": {int(o["option"]): a_ranks[opt_idx[int(o["option"])]] for o in opts},
        "f_rank": {int(o["option"]): f_ranks[opt_idx[int(o["option"])]] for o in opts},
        "pool_n_log": math.log1p(len(opts)), "greedy_n_names": float(n_inc),
        "greedy_present_frac": float(len(rec["present_slots"]) / n_inc) if n_inc else 0.0,
        "fmean_z": _zscore_map(opts, "path_fmean_max", "has_path"),
        "span_z": _zscore_map(opts, "span_logp_mean_max", "has_span"),
        "by_opt": {int(o["option"]): o for o in opts},
    }


def _base_vec(p: dict, idx: int, n_pairs: int, ctx: dict) -> list[float]:
    k = ctx["k"]
    old_frac, new_frac = p["c_old"] / k, p["c_new"] / k
    a_old, a_new = p["a_old"], p["a_new"]
    p_old, p_new = _sigmoid(a_old), _sigmoid(a_new)
    return [
        old_frac, new_frac, new_frac - old_frac, a_old, a_new, a_new - a_old,
        math.log((p["c_new"] + 0.5) / (p["c_old"] + 0.5)),
        float(p["c_old"] == 1), float(p["c_new"] == 1),
        p_old, p_new, p_new - p_old,
        (a_old - ctx["mean_a"]) / ctx["std_a"], (a_new - ctx["mean_a"]) / ctx["std_a"],
        ctx["a_rank"][p["old_opt"]], ctx["a_rank"][p["new_opt"]],
        ctx["f_rank"][p["old_opt"]], ctx["f_rank"][p["new_opt"]],
        float(idx) / max(1, n_pairs), ctx["pool_n_log"],
        ctx["greedy_n_names"], ctx["greedy_present_frac"],
    ]


def _path_vec(old_o: dict, new_o: dict, ctx: dict) -> list[float]:
    oh, nh = float(old_o.get("has_path", 0)), float(new_o.get("has_path", 0))
    op, np_ = float(old_o.get("path_prob_sum", 0.0)), float(new_o.get("path_prob_sum", 0.0))
    om, nm = float(old_o.get("path_mean_prob_sum", 0.0)), float(new_o.get("path_mean_prob_sum", 0.0))
    of, nf = float(old_o.get("path_fmean_max", 0.0)), float(new_o.get("path_fmean_max", 0.0))
    osr, nsr = float(old_o.get("start_rank_min", 0.0)), float(new_o.get("start_rank_min", 0.0))
    return [
        oh, nh, op, np_, np_ - op, om, nm, nm - om, of, nf, (nf - of) if (oh and nh) else 0.0,
        ctx["fmean_z"][int(old_o["option"])], ctx["fmean_z"][int(new_o["option"])],
        osr, nsr, (nsr - osr) if (oh and nh) else 0.0,
        float(old_o.get("first_pos_frac", 0.0)), float(new_o.get("first_pos_frac", 0.0)),
        float(old_o.get("cand0_present", 0)),
    ]


def _span_vec(old_o: dict, new_o: dict, ctx: dict) -> list[float]:
    oh, nh = float(old_o.get("has_span", 0)), float(new_o.get("has_span", 0))
    both = float(oh == 1.0 and nh == 1.0)
    osm, nsm = float(old_o.get("span_logp_mean_max", 0.0)), float(new_o.get("span_logp_mean_max", 0.0))
    osf, nsf = float(old_o.get("span_first_tok_logp_max", 0.0)), float(new_o.get("span_first_tok_logp_max", 0.0))
    return [
        oh, nh, both, float(old_o.get("span_cov_frac", 0.0)), float(new_o.get("span_cov_frac", 0.0)),
        osm, nsm, (nsm - osm) if both else 0.0,
        ctx["span_z"][int(old_o["option"])], ctx["span_z"][int(new_o["option"])],
        float(old_o.get("span_logp_min_max", 0.0)), float(new_o.get("span_logp_min_max", 0.0)),
        osf, nsf, (nsf - osf) if both else 0.0,
        float(old_o.get("span_minus_path_fmean", 0.0)), float(new_o.get("span_minus_path_fmean", 0.0)),
    ]


def pair_feature_matrix(records: list[dict], pairs_per_paper: list[list[dict]],
                        feature_set: str = "freq_a_path_span") -> tuple[np.ndarray, tuple[str, ...]]:
    """Build exact V2 ablation feature matrix for freq_a (22), freq_a_path (41), or freq_a_path_span (58)."""
    if feature_set == "freq_a":
        names = BASE_FEATURES
    elif feature_set == "freq_a_path":
        names = BASE_FEATURES + PATH_FEATURES
    elif feature_set == "freq_a_path_span":
        names = V2_58_FEATURES
    else:
        raise ValueError(f"unknown feature_set {feature_set!r}")
    rows = []
    for rec, pairs in zip(records, pairs_per_paper):
        if not pairs:
            continue
        ctx = _pool_context(rec)
        n_p = len(pairs)
        for idx, p in enumerate(pairs):
            row = _base_vec(p, idx, n_p, ctx)
            if feature_set in ("freq_a_path", "freq_a_path_span"):
                old_o, new_o = ctx["by_opt"][p["old_opt"]], ctx["by_opt"][p["new_opt"]]
                row.extend(_path_vec(old_o, new_o, ctx))
                if feature_set == "freq_a_path_span":
                    row.extend(_span_vec(old_o, new_o, ctx))
            rows.append(row)
    if not rows:
        return np.zeros((0, len(names)), dtype=np.float64), names
    return np.asarray(rows, dtype=np.float64), names


def monotonic_constraints(feature_names: tuple[str, ...]) -> list[int]:
    """Return +1/-1/0 monotonicity vector matching V2 recall_hgb."""
    return [1 if n in MONOTONE_POS else (-1 if n in MONOTONE_NEG else 0) for n in feature_names]


def feature_schema_hash(feature_names: tuple[str, ...] | list[str]) -> str:
    """Stable SHA-256 over ordered feature names."""
    return hashlib.sha256(json.dumps(list(feature_names)).encode("utf-8")).hexdigest()


def feature_matrix_hash(X: np.ndarray, feature_names: tuple[str, ...] | list[str]) -> str:
    """Stable SHA-256 over ordered names and float64 matrix bytes."""
    h = hashlib.sha256()
    h.update(json.dumps(list(feature_names)).encode("utf-8"))
    h.update(np.ascontiguousarray(X, dtype=np.float64).tobytes())
    return h.hexdigest()


def audit_feature_matrix(X: np.ndarray, feature_names: tuple[str, ...] | list[str],
                         requested: tuple[str, ...] | list[str] | None = None,
                         drop_constant: bool = False) -> dict:
    """Audit feature integrity: names, order, duplicates, forbidden tokens, finiteness, missingness, variance."""
    names = list(feature_names)
    if len(set(names)) != len(names):
        dups = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"duplicate feature columns: {dups}")
    for n in names:
        low = n.lower()
        for tok in FORBIDDEN_FEATURE_TOKENS:
            if tok in low:
                raise ValueError(f"forbidden feature name {n!r} matched {tok!r}")
    if requested is not None and list(requested) != names:
        raise ValueError("feature order or membership mismatch against requested schema")
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(names):
        raise ValueError(f"feature matrix shape {arr.shape} disagrees with {len(names)} names")
    if arr.size and not np.all(np.isfinite(arr)):
        bad = [names[j] for j in range(arr.shape[1]) if not np.all(np.isfinite(arr[:, j]))]
        raise ValueError(f"non-finite values in columns: {bad}")
    miss_rates = {names[j]: float(np.isnan(arr[:, j]).mean()) if arr.shape[0] else 0.0 for j in range(arr.shape[1])}
    variances = {names[j]: float(np.var(arr[:, j])) if arr.shape[0] else 0.0 for j in range(arr.shape[1])}
    const_cols = [n for n, v in variances.items() if v <= 1e-12]
    dropped = list(const_cols) if drop_constant else []
    fitted = [n for n in names if n not in dropped]
    return {
        "requested": list(requested) if requested is not None else list(names),
        "available": list(names), "computed": list(names), "fitted": fitted,
        "ordered_names": names, "schema_hash": feature_schema_hash(names),
        "matrix_hash": feature_matrix_hash(arr, names),
        "n_rows": int(arr.shape[0]), "n_cols": int(arr.shape[1]),
        "missing_rates": miss_rates, "variances": variances,
        "constant_cols": const_cols, "dropped_cols": dropped,
        "drop_reasons": {n: "constant_variance" for n in dropped},
    }
