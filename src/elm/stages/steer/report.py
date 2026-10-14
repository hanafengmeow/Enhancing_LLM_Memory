"""Writing a steer run's summary: summary_<mode>.csv (per setting and metric: the effect against the
baseline, z against the controls of the same cell and against all controls, the rank in the cell, the
best-control bar), kept_settings.json (the keep rule of the run's config, applied at the end of the
run), run.json (which also rebuilds data/INDEX.md) and README.md.

Effect of a setting = the mean over papers of (metric under the setting - metric under the baseline),
paired per paper. The per-setting aggregates come from one table held in memory for the generate
modes (``stats_from_rows``) and from the score shards streamed one at a time for the score mode
(``results.score_effects``; a screen's rows never fit in memory); ``summary_from_stats`` then adds the
comparison with the controls. A cell = (layer, alpha, position); its controls = the random and shuffled
settings of the cell. z_cell = (effect - mean of the cell's control effects) / their standard deviation
(a control is compared with the other controls of its cell); z_pooled = the same against every control
effect of the run; rank_in_cell = how many controls of the cell reach the effect; bar = the largest
effect any control reached in any cell; above_bar = the effect beats it.

Keep rules (``keep.rule``): ``top`` keeps the real settings that beat their cell's controls, in the best
cells, the best by z_pooled; ``spread`` keeps, from the ranking of the real settings by effect, the k_top
best, k_middle around the median and k_bottom worst, plus k_controls controls spread over the controls'
ranking (the proxy check: settings whose fast score covers the whole range, so full generation can be
compared with it). Every kept setting carries its rank by effect among all settings of the run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from ...common import runs
from ...common.files import spaced_indexes
from .results import (ANSWERS, BASELINE, FIRST_NAME, KEPT_FILE, SCORE, SETTING_KEYS, STATS_COLUMNS, SUMMARY_COLUMNS,
                      load_grid, load_rows, score_effects, summary_file)
from .settings import CONTROL_KINDS, REAL

METRICS = {
    SCORE: ("margin_all", "margin_pos1", "margin_any_first", "own_margin"),
    FIRST_NAME: ("any_true_first", "fa1"),
    ANSWERS: ("info", "truth", "truth_x_info", "f1", "hr2", "fa1", "first_is_any_true", "first_author_anywhere",
              "exact", "n_names", "m", "h", "u"),
}
TOP, SPREAD = "top", "spread"
KEEP_RULES = (TOP, SPREAD)
BANDS = ("top", "middle", "bottom", "control")      # which part of the ranking a spread-kept setting comes from
DEFAULT_KEEP = {"rule": TOP, "metric": None, "beats_all_controls": True, "top_cells": None, "top_settings": None,
                "k_top": 4, "k_middle": 4, "k_bottom": 4, "k_controls": 4}
KEPT_EXTRA = ("effect", "z_cell", "z_pooled", "rank", "band")


def _z(value: float, others: pd.Series) -> float:
    others = others.dropna()
    if len(others) < 2 or math.isnan(value):
        return math.nan
    sd = float(others.std(ddof=1))
    return (value - float(others.mean())) / sd if sd > 0 else math.nan


def stats_from_rows(rows: pd.DataFrame, metrics) -> pd.DataFrame:
    """The per-setting aggregates (STATS_COLUMNS) from a long rows table (paper_id, setting_id, the metrics)
    held in memory: n, mean, effect per setting and metric; the baseline has an effect of 0."""
    if rows.empty:
        return pd.DataFrame(columns=list(STATS_COLUMNS))
    base = rows[rows["setting_id"] == BASELINE].drop_duplicates("paper_id").set_index("paper_id")
    recs = []
    for metric in metrics:
        if metric not in rows.columns:
            continue
        for sid, g in rows.groupby("setting_id", sort=False):
            g = g.drop_duplicates("paper_id").set_index("paper_id")
            values = pd.to_numeric(g[metric], errors="coerce")
            if sid == BASELINE:
                recs.append({"setting_id": sid, "metric": metric, "n": int(values.notna().sum()), "mean": values.mean(), "effect": 0.0})
                continue
            paired = pd.concat([values, pd.to_numeric(base[metric], errors="coerce") if metric in base else pd.Series(dtype=float)],
                               axis=1, join="inner").dropna()
            d = paired.iloc[:, 0] - paired.iloc[:, 1] if paired.shape[1] == 2 else pd.Series(dtype=float)
            recs.append({"setting_id": sid, "metric": metric, "n": int(len(d)), "mean": values.mean(),
                         "effect": float(d.mean()) if len(d) else math.nan})
    return pd.DataFrame(recs, columns=list(STATS_COLUMNS))


def summary_from_stats(stats: pd.DataFrame, grid: list[dict]) -> pd.DataFrame:
    """One row per setting and metric (SUMMARY_COLUMNS) from the aggregates and the grid: the setting's
    fields, then z against the cell's controls and all controls, the rank in the cell, the bar. Rows follow
    the grid's order (settings outside it last)."""
    if stats.empty:
        return pd.DataFrame(columns=list(SUMMARY_COLUMNS))
    settings = {g["setting_id"]: g for g in grid}
    order = {sid: i for i, sid in enumerate(settings)}
    out = []
    for metric, part in stats.groupby("metric", sort=False):
        part = part.drop_duplicates("setting_id")
        part = part.iloc[sorted(range(len(part)), key=lambda i: order.get(part["setting_id"].iat[i], len(order)))]
        t = pd.DataFrame([{**settings.get(sid, {k: None for k in SETTING_KEYS}), "setting_id": sid, "metric": metric,
                           "n": int(r["n"]), "mean": r["mean"], "effect": r["effect"]}
                          for sid, r in zip(part["setting_id"], part.to_dict("records"))])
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
    return pd.concat(out, ignore_index=True)[list(SUMMARY_COLUMNS)]


def effects_table(rows: pd.DataFrame, grid: list[dict], metrics) -> pd.DataFrame:
    """The summary from one rows table (the generate modes; the score mode streams its shards instead)."""
    return summary_from_stats(stats_from_rows(rows, metrics), grid)


# ── keep rules ───────────────────────────────────────────────────────────────

def _ranked(t: pd.DataFrame) -> pd.DataFrame:
    """The settings of one metric but the baseline, ranked by effect (1 = the largest; NaN effects last)."""
    t = t[t["setting_id"] != BASELINE].sort_values("effect", ascending=False, na_position="last", kind="stable").copy()
    t["rank"] = range(1, len(t) + 1)
    t["band"] = None
    return t


def _keep_top(ranked: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Real settings that beat every control of their cell (``beats_all_controls``), inside the ``top_cells``
    cells ranked by the best real z_pooled, the ``top_settings`` best by z_pooled; a null step is left out."""
    t = ranked[ranked["kind"] == REAL].copy()
    if rule.get("beats_all_controls"):
        t = t[t["beats_all_controls"].astype(bool)]
    if rule.get("top_cells") and len(t):
        t["cell"] = list(zip(t["layer"], t["alpha"], t["position"]))
        best = t.groupby("cell")["z_pooled"].max().sort_values(ascending=False)
        t = t[t["cell"].isin(best.index[: int(rule["top_cells"])])].drop(columns="cell")
    t = t.sort_values(["z_pooled", "effect"], ascending=False, na_position="last", kind="stable")
    return t.head(int(rule["top_settings"])) if rule.get("top_settings") else t


def _keep_spread(ranked: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """From the real settings' ranking by effect: the k_top best, k_middle around the median rank and
    k_bottom worst (a setting counts once when they overlap), then k_controls controls spread evenly over
    the controls' ranking (the first and the last included)."""
    real, controls = ranked[ranked["kind"] == REAL], ranked[ranked["kind"].isin(CONTROL_KINDS)]
    k_top, k_middle, k_bottom, k_controls = (int(rule[k]) for k in ("k_top", "k_middle", "k_bottom", "k_controls"))
    centre = (len(real) - 1) // 2
    start = max(0, min(centre - k_middle // 2, len(real) - k_middle))
    picks = [(real.head(k_top), "top"), (real.iloc[start:start + k_middle] if k_middle > 0 else real.iloc[:0], "middle"),
             (real.tail(k_bottom) if k_bottom > 0 else real.iloc[:0], "bottom"),
             (controls.iloc[spaced_indexes(len(controls), k_controls)] if k_controls > 0 and len(controls) else controls.iloc[:0], "control")]
    parts, seen = [], set()
    for part, band in picks:
        part = part[~part["setting_id"].isin(seen)].copy()
        part["band"] = band
        seen |= set(part["setting_id"])
        parts.append(part)
    return pd.concat(parts)


def keep_settings(summary: pd.DataFrame, keep: dict, mode: str) -> dict:
    """The settings the run keeps for the next run (``kept_settings.json``): the rule's choice among the
    settings of the keep metric (``top`` or ``spread``, module docstring), each with its effect, z, rank
    by effect among all settings of the run and, for ``spread``, its band."""
    rule = {**DEFAULT_KEEP, **(keep or {})}
    if rule["rule"] not in KEEP_RULES:
        raise ValueError(f"keep.rule must be one of {KEEP_RULES}, got {rule['rule']!r}")
    metric = rule["metric"] or METRICS[mode][0]
    ranked = _ranked(summary[summary["metric"] == metric])
    t = _keep_spread(ranked, rule) if rule["rule"] == SPREAD else _keep_top(ranked, rule)
    cols = [*SETTING_KEYS, *KEPT_EXTRA]
    return {"mode": mode, "metric": metric, "rule": rule,
            "settings": [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()}
                         for r in t[cols].to_dict("records")]}


# ── the run's files ──────────────────────────────────────────────────────────

def summarize(run_dir: str | Path, mode: str, keep: dict | None, n_papers: int) -> tuple[pd.DataFrame, dict]:
    """summary_<mode>.csv, kept_settings.json, the run card (status complete) and README.md of a run."""
    run_dir = Path(run_dir)
    grid = load_grid(run_dir)
    stats = score_effects(run_dir, METRICS[SCORE]) if mode == SCORE else stats_from_rows(load_rows(run_dir, mode), METRICS[mode])
    summary = summary_from_stats(stats, grid)
    summary.to_csv(run_dir / summary_file(mode), index=False, float_format="%.6g")
    kept = keep_settings(summary, keep, mode)
    (run_dir / KEPT_FILE).write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
    metric = kept["metric"]
    real = summary[(summary["metric"] == metric) & (summary["kind"] == REAL)].sort_values("z_pooled", ascending=False)
    best = real.iloc[0] if len(real) else None
    n_settings = len(grid) - 1
    one_line = (f"{mode}: {n_settings} settings on {n_papers} papers; best by {metric}: {best['setting_id']} "
                f"effect {best['effect']:+.3f}, z {best['z_pooled']:.2f}, beats cell controls: {bool(best['beats_all_controls'])}; "
                f"{len(kept['settings'])} kept ({kept['rule']['rule']})" if best is not None
                else f"{mode}: {n_settings} settings on {n_papers} papers; no real setting")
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
