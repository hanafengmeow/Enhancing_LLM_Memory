"""Writing a steer run's summary: summary_<mode>.csv (per setting and metric: the effect against the
baseline, z against the controls of the same cell and against all controls, the rank in the cell, the
best-control bar), kept_settings.json (the keep rule of the run's config, applied at the end of the
run), run.json (which also rebuilds data/INDEX.md) and README.md.

Effect of a setting = the mean over papers of (metric under the setting - metric under the baseline),
paired per paper. A cell = (layer, alpha, position); its controls = the random and shuffled settings
of the cell. z_cell = (effect - mean of the cell's control effects) / their standard deviation (a
control is compared with the other controls of its cell); z_pooled = the same against every control
effect of the run; rank_in_cell = how many controls of the cell reach the effect; bar = the largest
effect any control reached in any cell; above_bar = the effect beats it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from ...common import runs
from .results import (ANSWERS, BASELINE, FIRST_NAME, KEPT_FILE, SCORE, SETTING_KEYS, SUMMARY_COLUMNS, load_grid,
                      load_rows, summary_file)
from .settings import CONTROL_KINDS, REAL

METRICS = {
    SCORE: ("margin_all", "margin_pos1", "margin_any_first", "own_margin"),
    FIRST_NAME: ("any_true_first", "fa1"),
    ANSWERS: ("info", "truth", "truth_x_info", "f1", "hr2", "fa1", "first_is_any_true", "first_author_anywhere",
              "exact", "n_names", "m", "h", "u"),
}
DEFAULT_KEEP = {"metric": None, "beats_all_controls": True, "top_cells": None, "top_settings": None}


def _z(value: float, others: pd.Series) -> float:
    others = others.dropna()
    if len(others) < 2 or math.isnan(value):
        return math.nan
    sd = float(others.std(ddof=1))
    return (value - float(others.mean())) / sd if sd > 0 else math.nan


def effects_table(rows: pd.DataFrame, grid: list[dict], metrics) -> pd.DataFrame:
    """One row per setting and metric (SUMMARY_COLUMNS), from the long rows table (paper_id, setting_id,
    the metrics) and the grid; the baseline row carries the mean and an effect of 0."""
    if rows.empty:
        return pd.DataFrame(columns=list(SUMMARY_COLUMNS))
    base = rows[rows["setting_id"] == BASELINE].drop_duplicates("paper_id").set_index("paper_id")
    settings = {g["setting_id"]: g for g in grid}
    out = []
    for metric in metrics:
        if metric not in rows.columns:
            continue
        recs = []
        for sid, g in rows.groupby("setting_id", sort=False):
            meta = settings.get(sid, {k: None for k in SETTING_KEYS})
            g = g.drop_duplicates("paper_id").set_index("paper_id")
            values = pd.to_numeric(g[metric], errors="coerce")
            if sid == BASELINE:
                recs.append({**meta, "setting_id": sid, "metric": metric, "n": int(values.notna().sum()), "mean": values.mean(), "effect": 0.0})
                continue
            paired = pd.concat([values, pd.to_numeric(base[metric], errors="coerce") if metric in base else pd.Series(dtype=float)],
                               axis=1, join="inner").dropna()
            d = paired.iloc[:, 0] - paired.iloc[:, 1] if paired.shape[1] == 2 else pd.Series(dtype=float)
            recs.append({**meta, "setting_id": sid, "metric": metric, "n": int(len(d)), "mean": values.mean(),
                         "effect": float(d.mean()) if len(d) else math.nan})
        t = pd.DataFrame(recs)
        t["cell"] = list(zip(t["layer"], t["alpha"], t["position"]))
        is_control = t["kind"].isin(CONTROL_KINDS)
        pooled = t.loc[is_control, "effect"]
        bar = float(pooled.max()) if pooled.notna().any() else math.nan
        for i in t.index:
            cell_controls = t[(t["cell"] == t.at[i, "cell"]) & is_control & (t.index != i)]["effect"]
            e = t.at[i, "effect"]
            t.at[i, "z_cell"] = _z(e, cell_controls)
            t.at[i, "z_pooled"] = _z(e, pooled[pooled.index != i])
            t.at[i, "rank_in_cell"] = int((cell_controls.dropna() >= e).sum()) if not math.isnan(e) else math.nan
            t.at[i, "n_controls_in_cell"] = int(cell_controls.notna().sum())
            t.at[i, "beats_all_controls"] = bool(t.at[i, "n_controls_in_cell"] > 0 and t.at[i, "rank_in_cell"] == 0)
            t.at[i, "bar"] = bar
            t.at[i, "above_bar"] = bool(not math.isnan(bar) and not math.isnan(e) and e > bar)
        t.loc[t["setting_id"] == BASELINE, ["z_cell", "z_pooled", "rank_in_cell", "beats_all_controls", "above_bar"]] = math.nan
        out.append(t.drop(columns="cell"))
    return pd.concat(out, ignore_index=True)[list(SUMMARY_COLUMNS)] if out else pd.DataFrame(columns=list(SUMMARY_COLUMNS))


def keep_settings(summary: pd.DataFrame, keep: dict, mode: str) -> dict:
    """The settings the run keeps for the next run (``kept_settings.json``): real settings of the keep
    metric that beat every control of their cell (``beats_all_controls``), inside the ``top_cells`` cells
    ranked by the best real z_pooled, the ``top_settings`` best by z_pooled; a null rule keeps that step out."""
    rule = {**DEFAULT_KEEP, **(keep or {})}
    metric = rule["metric"] or METRICS[mode][0]
    t = summary[(summary["metric"] == metric) & (summary["kind"] == REAL)].copy()
    if rule.get("beats_all_controls"):
        t = t[t["beats_all_controls"].astype(bool)]
    if rule.get("top_cells") and len(t):
        t["cell"] = list(zip(t["layer"], t["alpha"], t["position"]))
        best = t.groupby("cell")["z_pooled"].max().sort_values(ascending=False)
        t = t[t["cell"].isin(best.index[: int(rule["top_cells"])])].drop(columns="cell")
    t = t.sort_values(["z_pooled", "effect"], ascending=False, na_position="last")
    if rule.get("top_settings"):
        t = t.head(int(rule["top_settings"]))
    cols = [*SETTING_KEYS, "effect", "z_cell", "z_pooled"]
    return {"mode": mode, "metric": metric, "rule": rule,
            "settings": [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()}
                         for r in t[cols].to_dict("records")]}


def summarize(run_dir: str | Path, mode: str, keep: dict | None, n_papers: int) -> tuple[pd.DataFrame, dict]:
    """summary_<mode>.csv, kept_settings.json, the run card (status complete) and README.md of a run."""
    run_dir = Path(run_dir)
    grid = load_grid(run_dir)
    rows = load_rows(run_dir, mode)
    summary = effects_table(rows, grid, METRICS[mode])
    summary.to_csv(run_dir / summary_file(mode), index=False, float_format="%.6g")
    kept = keep_settings(summary, keep, mode)
    (run_dir / KEPT_FILE).write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
    metric = kept["metric"]
    real = summary[(summary["metric"] == metric) & (summary["kind"] == REAL)].sort_values("z_pooled", ascending=False)
    best = real.iloc[0] if len(real) else None
    n_settings = len(grid) - 1
    one_line = (f"{mode}: {n_settings} settings on {n_papers} papers; best by {metric}: {best['setting_id']} "
                f"effect {best['effect']:+.3f}, z {best['z_pooled']:.2f}, beats cell controls: {bool(best['beats_all_controls'])}; "
                f"{len(kept['settings'])} kept" if best is not None else f"{mode}: {n_settings} settings on {n_papers} papers; no real setting")
    sentences = [f"Mode {mode}: {n_settings} settings ({int((summary['kind'] == REAL).sum() / max(1, summary['metric'].nunique()))} real) "
                 f"on {n_papers} papers, the baseline run in the same job.",
                 (f"The best real setting by {metric} is {best['setting_id']} (effect {best['effect']:+.4f} against the baseline, "
                  f"z {best['z_cell']:.2f} in its cell, {best['z_pooled']:.2f} against all controls; the best-control bar is {best['bar']:.4f})."
                  if best is not None else "No real setting was run."),
                 f"The keep rule ({kept['rule']}) kept {len(kept['settings'])} settings for the next run (kept_settings.json)."]
    card = runs.write_run_card(run_dir, status="complete", n_papers=n_papers, n_settings=n_settings, mode=mode,
                               one_line_result=one_line, result_sentences=sentences)
    _write_readme(run_dir, card, mode, summary, metric)
    return summary, kept


def _write_readme(run_dir: Path, card: dict, mode: str, summary: pd.DataFrame, metric: str) -> None:
    top = summary[summary["metric"] == metric].sort_values("z_pooled", ascending=False).head(20)
    cols = ["setting_id", "n", "mean", "effect", "z_cell", "z_pooled", "rank_in_cell", "beats_all_controls", "above_bar"]
    lines = [f"# Run `{card['run_id']}` -- Step 3: steering ({mode})", "",
             "Written by the code (`elm.stages.steer.report`). Settings are in `run.json` and `grid.json`; the vectors come from",
             "the vectors runs in `upstream_runs`. Every file and column is defined in `src/elm/stages/steer/README.md`.", "",
             "## Result in 3 sentences", ""] + [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences", []), 1)] + ["",
             f"## Top settings by `{metric}` (z against all controls)", "", "```",
             top[cols].round(4).to_string(index=False) if len(top) else "(nothing)", "```", ""]
    (run_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
