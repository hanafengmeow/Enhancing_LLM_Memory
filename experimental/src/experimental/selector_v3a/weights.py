"""A1-A3 sample weighting, A4-A6 paper-level pooling weights, block-grouped folds, and model holdout."""

from __future__ import annotations

import numpy as np


def kish_effective_n(w: np.ndarray) -> float:
    """Compute Kish effective sample size (sum w)^2 / sum(w^2)."""
    arr = np.asarray(w, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    denom = float(np.sum(arr ** 2))
    if denom <= 0.0:
        return 0.0
    return float((np.sum(arr) ** 2) / denom)


def uniform_weights(n: int) -> np.ndarray:
    """Return length-n unit weights."""
    return np.ones(int(n), dtype=np.float64)


def paper_equal_weights(item_ids: list[str] | np.ndarray) -> np.ndarray:
    """A1: equalize total weight per unique paper, normalized to mean 1.0 across rows."""
    n = len(item_ids)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    counts: dict[str, int] = {}
    for pid in item_ids:
        counts[pid] = counts.get(pid, 0) + 1
    raw = np.array([1.0 / counts[pid] for pid in item_ids], dtype=np.float64)
    return raw * (n / float(np.sum(raw)))


def class_weights(y_cls: np.ndarray, scheme: str = "balanced_keep_zero", zero_floor: float = 0.25) -> np.ndarray:
    """A2: class weighting over {-1, 0, +1} keeping unchanged (y_cls == 0) strictly positive."""
    if float(zero_floor) <= 0.0:
        raise ValueError(f"zero_floor must be strictly positive so unchanged examples stay weighted, got {zero_floor}")
    y = np.asarray(y_cls, dtype=int)
    n = y.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if scheme == "uniform":
        return uniform_weights(n)
    if scheme != "balanced_keep_zero":
        raise ValueError(f"unknown class weight scheme {scheme!r}")
    present = np.unique(y)
    n_c = len(present)
    raw = np.ones(n, dtype=np.float64)
    for c in present:
        mask = y == c
        cnt = int(mask.sum())
        w_c = n / float(n_c * cnt)
        if c == 0:
            w_c = max(float(zero_floor), w_c)
        raw[mask] = w_c
    # Keep zero_floor strictly respected before returning (re-scale non-zero if needed)
    if np.any(y == 0) and raw[y == 0].min() < float(zero_floor):
        raw[y == 0] = float(zero_floor)
    return raw


def mine_hard_weights(oof_pred: np.ndarray, y_true: np.ndarray, base_weights: np.ndarray | None = None,
                      mode: str = "margin_error", top_frac: float = 0.25, boost: float = 2.0) -> np.ndarray:
    """A3: build-only OOF hard-example weighting by residual error and near-zero decision margin."""
    pred = np.asarray(oof_pred, dtype=np.float64)
    tgt = np.asarray(y_true, dtype=np.float64)
    n = pred.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if pred.shape != tgt.shape:
        raise ValueError(f"oof_pred shape {pred.shape} != y_true shape {tgt.shape}")
    if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(tgt))):
        raise ValueError("oof_pred and y_true must be finite")
    base = uniform_weights(n) if base_weights is None else np.asarray(base_weights, dtype=np.float64).copy()
    if mode == "error":
        score = np.abs(tgt - pred)
    elif mode == "margin":
        score = 1.0 / (1.0 + np.abs(pred))
    elif mode == "margin_error":
        score = np.abs(tgt - pred) + 0.1 / (1.0 + np.abs(pred))
    else:
        raise ValueError(f"unknown hard mining mode {mode!r}")
    k_hard = max(1, int(np.ceil(float(top_frac) * n)))
    order = np.argsort(-score, kind="mergesort")
    hard_mask = np.zeros(n, dtype=bool)
    hard_mask[order[:k_hard]] = True
    raw = base * np.where(hard_mask, float(boost), 1.0)
    return raw * (n / float(np.sum(raw)))


def pooled_view_weights(item_ids: list[str], models: list[str], ks: list[int],
                        mode: str = "paper_equal") -> tuple[np.ndarray, dict]:
    """A4-A6: compute weights across repeated (paper, model, K) views and report effective counts."""
    n = len(item_ids)
    if n == 0:
        return np.zeros(0, dtype=np.float64), {"raw_rows": 0, "unique_papers": 0, "unique_views": 0, "kish_n_eff": 0.0, "mode": mode}
    if not (len(models) == n and len(ks) == n):
        raise ValueError("item_ids, models, and ks must have equal length")
    if mode == "uniform":
        w = uniform_weights(n)
    elif mode == "paper_equal":
        w = paper_equal_weights(item_ids)
    elif mode == "view_equal":
        view_keys = [f"{pid}|{m}|{k}" for pid, m, k in zip(item_ids, models, ks)]
        w = paper_equal_weights(view_keys)
    else:
        raise ValueError(f"unknown pooled weight mode {mode!r}")
    unique_papers = len(set(item_ids))
    unique_views = len({(pid, m, int(k)) for pid, m, k in zip(item_ids, models, ks)})
    return w, {
        "raw_rows": n,
        "unique_papers": unique_papers,
        "unique_views": unique_views,
        "kish_n_eff": kish_effective_n(w),
        "mode": mode,
    }


def assign_block_folds(blocks: list[str] | np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Assign author blocks to balanced folds so all views of each paper/block stay together."""
    arr = np.asarray(blocks)
    ids, counts = np.unique(arr, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(ids))
    order = order[np.argsort(-counts[order], kind="stable")]
    sizes, fold_of = np.zeros(int(n_folds), dtype=int), {}
    for idx in order:
        f = int(np.argmin(sizes))
        fold_of[ids[idx]] = f
        sizes[f] += int(counts[idx])
    return np.array([fold_of[b] for b in arr], dtype=int)


def assert_disjoint_blocks(train_blocks, eval_blocks) -> None:
    """Refuse any overlap of author blocks between train and evaluation sets."""
    overlap = set(train_blocks) & set(eval_blocks)
    if overlap:
        raise ValueError(f"author block overlap between train and eval: {len(overlap)} blocks, e.g. {sorted(overlap)[:3]}")


def leave_one_model_out_mask(models: list[str] | np.ndarray, target_model: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_mask, eval_mask) holding out the entire target model during fit and selection."""
    arr = np.asarray(models)
    ev = arr == target_model
    return ~ev, ev
