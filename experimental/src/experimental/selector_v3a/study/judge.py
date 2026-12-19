"""Serializable frozen judge bundling build-only transforms, schema hash, and tuned utility threshold."""

from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import numpy as np

from .. import SCHEMA_VERSION, features, objectives, proposals


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_frozen_judge(fitted: dict, tau: float, *, condition: str, train_models: list[str], train_ks: list[int],
                       split_version: str, max_challengers: int = 10, strict_freq: bool = False,
                       feature_set: str = "freq_a_path_span", lam: float = 1.0,
                       alpha_cv_mode: str = "fixed") -> dict:
    """Freeze a fitted sklearn pipeline (all scalers fit strictly on Paper build) with provenance."""
    return {
        "schema_version": SCHEMA_VERSION,
        "condition": condition,
        "objective": fitted["objective"],
        "estimator": fitted["estimator"],
        "selected_alpha": fitted.get("alpha"),
        "alpha_cv_mode": alpha_cv_mode,
        "feature_set": feature_set,
        "feature_names": tuple(fitted["feature_names"]),
        "schema_hash": fitted["schema_hash"],
        "tau": float(tau),
        "lam": float(lam),
        "train_models": sorted(set(train_models)),
        "train_ks": sorted({int(k) for k in train_ks}),
        "split_version": split_version,
        "max_challengers": int(max_challengers),
        "strict_freq": bool(strict_freq),
        "n_rows": int(fitted["n_rows"]),
        "kish_n_eff": float(fitted["kish_n_eff"]),
        "model": fitted["model"],
    }


def save_frozen_judge(judge: dict, out_dir: str | Path, name: str) -> dict:
    """Serialize frozen judge to `<name>_judge.pt` (gitignored under experimental/data/runs) and return metadata."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fname = f"{name}_judge.pt"
    fpath = out / fname
    joblib.dump(judge, fpath, compress=3)
    return {
        "name": name,
        "file": fname,
        "sha256": _sha256(fpath),
        "bytes": fpath.stat().st_size,
        "condition": judge["condition"],
        "objective": judge["objective"],
        "estimator": judge["estimator"],
        "selected_alpha": judge.get("selected_alpha"),
        "alpha_cv_mode": judge.get("alpha_cv_mode", "fixed"),
        "feature_set": judge["feature_set"],
        "schema_hash": judge["schema_hash"],
        "tau": judge["tau"],
        "lam": judge["lam"],
        "train_models": ",".join(judge["train_models"]),
        "train_ks": ",".join(str(k) for k in judge["train_ks"]),
        "split_version": judge["split_version"],
        "n_rows": judge["n_rows"],
        "kish_n_eff": judge["kish_n_eff"],
    }


def load_frozen_judge(path: str | Path) -> dict:
    """Load a previously serialized frozen judge without refitting any transform."""
    judge = joblib.load(Path(path))
    if judge.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"judge schema_version {judge.get('schema_version')!r} != {SCHEMA_VERSION!r}")
    return judge


def score_view_with_judge(judge: dict, view_rows: list[dict]) -> tuple[list[dict], np.ndarray]:
    """Score any Paper or cross-task (e.g. PopQA) view with a frozen judge (zero refitting, schema enforced)."""
    recs = [
        proposals.build_paper_record(
            r.get("paper_id") or r["item_id"],
            r["greedy_text"],
            r["greedy_finish"],
            r["options"],
            int(r["k"]),
        )
        for r in view_rows
    ]
    ps = [
        proposals.build_expanded_pairs(
            rec, max_challengers=int(judge["max_challengers"]), strict_freq=bool(judge["strict_freq"]),
        )
        for rec in recs
    ]
    X, names = features.pair_feature_matrix(recs, ps, feature_set=judge["feature_set"])
    actual_hash = features.feature_schema_hash(names)
    if actual_hash != judge["schema_hash"]:
        raise ValueError(f"frozen judge schema mismatch: {actual_hash[:12]} != {judge['schema_hash'][:12]}")
    u = objectives.predict_objective_utility(judge, X, names, lam=float(judge["lam"]))
    pair_keys = [(rec["paper_id"], int(p["slot"]), int(p["old_opt"]), int(p["new_opt"])) for rec, plist in zip(recs, ps) for p in plist]
    outs = objectives.apply_bipartite_outputs(recs, ps, u, tau=float(judge["tau"]), pair_keys=pair_keys)
    return outs, u
