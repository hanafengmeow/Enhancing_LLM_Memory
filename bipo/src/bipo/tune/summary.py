"""The tune run's summary: per pushed setting and paper group, its effect against the unpushed baseline on the same papers
(per paper: the setting's value minus the baseline's), with the paired interval and test over author blocks that CAA's
evaluate used (shared_core.stats.paired, core base.yaml evaluate: the papers of a block drawn and flipped together), the
rescued and lost papers (shared_core.stats.rescues), and, for a BiPO setting, how many of its strength's random controls
reach its effect on M. Exploratory: tune ranks, test confirms.

Example: on the 566 known tune papers, bipo-ep10-m1 names 0.112 true authors per paper and the baseline 0.078:
effect_m +0.034 (+3.4 per 100 papers) with its block-bootstrap interval; if 1 of the 4 strength-1 controls reaches
+0.034 or more, controls_above is 1.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from shared_core.common.config import load_config
from shared_core.stats.paired import bootstrap_ci, paired_permutation
from shared_core.stats.rescues import rescued_lost

from .settings import BASELINE, BIPO, RANDOM, Setting

ALL = "all"
EFFECT_METRICS = ("m", "m_strict", "h", "hr2", "info", "n_names")     # each gets an effect and an interval
TESTED = "m"                                                       # the one with a permutation p and the controls' rank


def evaluate_settings() -> dict:
    """n_permutations, n_bootstrap, ci_level from core base.yaml (CAA's), the seed its base seed."""
    cfg = load_config()
    return {**cfg["evaluate"], "seed": cfg["seed"]}


def effect_columns(d: np.ndarray, blocks: np.ndarray, metric: str, ev: dict) -> dict:
    lo, hi = bootstrap_ci(d, ev["n_bootstrap"], ev["seed"], ev["ci_level"], blocks)
    finite = d[~np.isnan(d)]
    return {f"effect_{metric}": float(finite.mean()) if finite.size else math.nan, f"ci_low_{metric}": lo,
            f"ci_high_{metric}": hi}


def summarize(rows: pd.DataFrame, settings: list[Setting]) -> pd.DataFrame:
    """One row per pushed setting and group (every group and ``all``), results.SUMMARY_COLUMNS."""
    ev = evaluate_settings()
    base = rows[rows["setting"] == BASELINE].set_index("paper_id")
    out = []
    for s in settings:
        if s.kind == BASELINE:
            continue
        mine = rows[rows["setting"] == s.id].set_index("paper_id").loc[base.index]
        for group in [ALL, *sorted(base["group"].unique())]:
            keep = np.ones(len(base), bool) if group == ALL else (base["group"] == group).to_numpy()
            b, x = base[keep], mine[keep]
            blocks = b["block_id"].to_numpy()
            row = {"setting": s.id, "kind": s.kind, "epoch": s.epoch, "multiplier": s.multiplier, "seed": s.seed,
                   "group": group, "n": int(keep.sum()), "m_base": float(b["m"].mean()), "m": float(x["m"].mean())}
            for metric in EFFECT_METRICS:
                d = x[metric].to_numpy(dtype=float) - b[metric].to_numpy(dtype=float)
                row.update(effect_columns(d, blocks, metric, ev))
            _, row["p_m"] = paired_permutation(x["m"].to_numpy(float) - b["m"].to_numpy(float), ev["n_permutations"],
                                               ev["seed"], blocks)
            rescued, lost = rescued_lost(b["m"].to_numpy(float), x["m"].to_numpy(float))
            row.update(rescued=int(rescued.sum()), lost=int(lost.sum()),
                       **{f"rescued_l{k}": int((rescued & (x["best_level"].to_numpy() == k)).sum()) for k in (1, 2, 3, 4)})
            out.append(row)
    df = pd.DataFrame(out)
    controls = df[df["kind"] == RANDOM]
    above, top = [], []
    for _, r in df.iterrows():
        mates = controls[(controls["multiplier"] == r["multiplier"]) & (controls["group"] == r["group"])]
        effects = mates[f"effect_{TESTED}"]
        above.append(int((effects >= r[f"effect_{TESTED}"]).sum()) if r["kind"] == BIPO else None)
        top.append(float(effects.max()) if r["kind"] == BIPO and len(effects) else None)
    df["controls_above"], df["max_control_effect_m"] = above, top
    return df
