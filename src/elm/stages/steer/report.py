"""Writing a steer run's summary: summary_<mode>.csv (per setting and metric, on the TARGET papers only:
the effect against the baseline, z against the controls of the same cell and against all controls, the
rank in the cell, the best-control bar, the same setting's z on the control papers), summary_<mode>_by_group.csv
(the same per group: target, guard, control), summary_<mode>_sign.csv (every +v setting next to its -v),
kept_settings.json (the keep rule, applied at the end of the run), run.json and README.md.

Effect of a setting = the mean over papers of (metric under the setting - under the baseline), paired per
paper. Selection (the effect, z, the keep rules) uses the target papers only (plan v3 section 1.5); guard
and control papers get their own per-setting summaries, and ``control_z_cell`` (the setting's z against
its cell's controls on the control papers) is the "gains on control papers above the nulls" signature of
section 7. The aggregates come from one table in memory (generate modes, ``stats_from_rows``) or from the
score shards streamed once (``results.score_effects_by_group``).

A cell = (layer, alpha, position); its controls = the random and shuffled settings of the cell (-v is
not a control and not real: ``eligible`` = a real +v setting). z_cell = (effect - mean of the cell's
control effects) / their standard deviation (a control against the other controls of its cell); z_pooled
= the same against every control effect of the run (reported only); rank_in_cell = how many controls of
the cell reach the effect; bar = the largest effect any control reached in any cell; above_bar = the
effect beats it; beats_all_controls = rank_in_cell is 0 (reported, not a filter).

Keep rules: keep.py (``keep_settings``, re-exported here); a run that keeps nothing while real settings ran
prints a WARNING and records ``n_kept: 0`` with the reason in run.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from ...common import runs
from ..label.results import CONTROL, TARGET
from .keep import (  # noqa: F401  (re-exported: the keep rules are read from here by the pipeline and the tests)
    BANDS, DEFAULT_KEEP, KEEP_RULES, KEPT_EXTRA, METRICS, NO_TARGETS, SPREAD, TOP, keep_metric, keep_settings,
)
from .results import (BASELINE, CELL_COLUMNS, GROUP_SUMMARY_COLUMNS, KEPT_FILE, SCORE, SETTING_KEYS, SIGN_COLUMNS,
                      STATS_COLUMNS, SUMMARY_COLUMNS, load_grid, load_rows, score_effects_by_group, sign_file,
                      summary_by_group_file, summary_file)
from .settings import CONTROL_KINDS, REAL

PLUS, MINUS = 1, -1


def _z(value: float, others: pd.Series) -> float:
    others = others.dropna()
    if len(others) < 2 or math.isnan(value):
        return math.nan
    sd = float(others.std(ddof=1))
    return (value - float(others.mean())) / sd if sd > 0 else math.nan


def _empty(columns) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


def stats_from_rows(rows: pd.DataFrame, metrics) -> pd.DataFrame:
    """The per-setting aggregates (STATS_COLUMNS) from a long rows table (paper_id, setting_id, the metrics)
    held in memory: n, mean, effect per setting and metric; the baseline has an effect of 0."""
    if rows.empty:
        return _empty(STATS_COLUMNS)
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


def stats_by_group(rows: pd.DataFrame, metrics, groups: dict[str, str]) -> dict[str, pd.DataFrame]:
    """``{group: STATS_COLUMNS table}`` of the papers of each group (paper -> group) in a rows table."""
    if rows.empty:
        return {}
    g_of = rows["paper_id"].map(groups)
    return {g: stats_from_rows(rows[g_of == g], metrics) for g in sorted(set(groups.values())) if (g_of == g).any()}


# ── the comparison with the controls ─────────────────────────────────────────

def summary_from_stats(stats: pd.DataFrame, grid: list[dict]) -> pd.DataFrame:
    """One row per setting and metric (SUMMARY_COLUMNS without ``control_z_cell``) from the aggregates
    and the grid: the setting's fields, ``eligible`` (a real +v setting), then z against the cell's
    controls and all controls, the rank in the cell, the bar. Rows follow the grid's order (settings
    outside it last)."""
    cols = [c for c in SUMMARY_COLUMNS if c != "control_z_cell"]
    if stats.empty:
        return _empty(cols)
    settings = {g["setting_id"]: g for g in grid}
    order = {sid: i for i, sid in enumerate(settings)}
    out = []
    for metric, part in stats.groupby("metric", sort=False):
        part = part.drop_duplicates("setting_id")
        part = part.iloc[sorted(range(len(part)), key=lambda i: order.get(part["setting_id"].iat[i], len(order)))]
        t = pd.DataFrame([{**settings.get(sid, {k: None for k in SETTING_KEYS}), "setting_id": sid, "metric": metric,
                           "n": int(r["n"]), "mean": r["mean"], "effect": r["effect"]}
                          for sid, r in zip(part["setting_id"], part.to_dict("records"))])
        t["eligible"] = (t["kind"] == REAL) & (pd.to_numeric(t["sign"], errors="coerce") == PLUS)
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
    return pd.concat(out, ignore_index=True)[cols]


def with_control_z(summary: pd.DataFrame, control_summary: pd.DataFrame | None) -> pd.DataFrame:
    """The selection table (SUMMARY_COLUMNS): ``summary`` (the targets) plus ``control_z_cell``, the same
    setting's z_cell on the control papers (empty without control papers)."""
    t = summary.copy()
    if control_summary is None or control_summary.empty or t.empty:
        t["control_z_cell"] = math.nan
    else:
        z = control_summary.drop_duplicates(["setting_id", "metric"]).set_index(["setting_id", "metric"])["z_cell"]
        t["control_z_cell"] = [z.get((s, m), math.nan) for s, m in zip(t["setting_id"], t["metric"])]
    return t[list(SUMMARY_COLUMNS)]


def effects_table(rows: pd.DataFrame, grid: list[dict], metrics) -> pd.DataFrame:
    """The selection table from one rows table of target papers (the generate modes; the score mode
    streams its shards instead); ``control_z_cell`` is empty."""
    return with_control_z(summary_from_stats(stats_from_rows(rows, metrics), grid), None)


def sign_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Every eligible setting whose -v was run, per metric (SIGN_COLUMNS): the effect of +v, of -v and
    their difference (+v minus -v; a push that works lowers what its opposite raises)."""
    if summary.empty:
        return _empty(SIGN_COLUMNS)
    fields = [k for k in SETTING_KEYS if k not in ("setting_id", "sign")]
    real = summary[summary["kind"] == REAL]
    minus = {(*(r[k] for k in fields), r["metric"]): r for r in real[pd.to_numeric(real["sign"], errors="coerce") == MINUS].to_dict("records")}
    rows = []
    for r in real[real["eligible"].astype(bool)].to_dict("records"):
        m = minus.get((*(r[k] for k in fields), r["metric"]))
        if m is None:
            continue
        rows.append({**{k: r[k] for k in SETTING_KEYS}, "metric": r["metric"], "n": r["n"], "effect_plus": r["effect"],
                     "effect_minus": m["effect"], "difference": r["effect"] - m["effect"], "minus_setting_id": m["setting_id"]})
    return pd.DataFrame(rows, columns=list(SIGN_COLUMNS))


# ── the run's files ──────────────────────────────────────────────────────────

def summarize(run_dir: str | Path, mode: str, keep: dict | None, groups: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """summary_<mode>.csv (the target papers), summary_<mode>_by_group.csv, summary_<mode>_sign.csv,
    kept_settings.json, the run card (status complete) and README.md of a run. ``groups`` = the run's
    papers and their label-run group (paper -> group)."""
    run_dir = Path(run_dir)
    grid = load_grid(run_dir)
    metrics = METRICS[mode]
    by_group = score_effects_by_group(run_dir, metrics, groups) if mode == SCORE else stats_by_group(load_rows(run_dir, mode), metrics, groups)
    summaries = {g: summary_from_stats(s, grid) for g, s in sorted(by_group.items())}
    summary = with_control_z(summaries.get(TARGET, _empty(SUMMARY_COLUMNS)), summaries.get(CONTROL))
    summary.to_csv(run_dir / summary_file(mode), index=False, float_format="%.6g")
    per_group = pd.concat([s.assign(group=g) for g, s in summaries.items()], ignore_index=True) if summaries else _empty(GROUP_SUMMARY_COLUMNS)
    per_group.reindex(columns=list(GROUP_SUMMARY_COLUMNS)).to_csv(run_dir / summary_by_group_file(mode), index=False, float_format="%.6g")
    signs = sign_table(summary)
    signs.to_csv(run_dir / sign_file(mode), index=False, float_format="%.6g")
    kept = keep_settings(summary, keep, mode)
    (run_dir / KEPT_FILE).write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
    metric = kept["metric"]
    real = summary[(summary["metric"] == metric) & summary["eligible"].astype(bool)].sort_values(["z_cell", "effect"], ascending=False)
    best = real.iloc[0] if len(real) else None
    n_settings, n_targets = len(grid) - 1, sum(g == TARGET for g in groups.values())
    n_real = sum(1 for g in grid if g.get("kind") == REAL and g.get("sign") == PLUS)
    counts = {g: sum(x == g for x in groups.values()) for g in sorted(set(groups.values()))}
    warning = f"0 settings kept while {n_real} real settings ran: {kept['reason']}" if kept["n_kept"] == 0 and n_real else None
    if kept["note"]:
        print(f"[steer] note: {kept['note']}")
    if warning:
        print(f"[steer] WARNING: {warning}")
    one_line = (f"{mode}: {n_settings} settings on {len(groups)} papers ({n_targets} targets); best by {metric} on targets: "
                f"{best['setting_id']} effect {best['effect']:+.3f}, z in cell {best['z_cell']:.2f}, control-paper z "
                f"{best['control_z_cell']:.2f}; {kept['n_kept']} kept ({kept['rule']['rule']})" if best is not None
                else f"{mode}: {n_settings} settings on {len(groups)} papers ({n_targets} targets); no eligible setting")
    one_line += f"; {kept['note']}" if kept["note"] else ""
    one_line += f"; WARNING: {warning}" if warning else ""
    sentences = [f"Mode {mode}: {n_settings} settings ({int(summary['eligible'].astype(bool).sum() / max(1, summary['metric'].nunique()))} eligible real +v) "
                 f"on {len(groups)} papers ({', '.join(f'{v} {k}' for k, v in counts.items())}), the baseline run in the same job; "
                 f"effects, z and the keep rule use the {n_targets} target papers only.",
                 (f"The best eligible setting by {metric} is {best['setting_id']} (effect {best['effect']:+.4f} against the baseline on "
                  f"targets, z {best['z_cell']:.2f} in its cell, {best['z_pooled']:.2f} against all controls; the best-control bar is "
                  f"{best['bar']:.4f}; on control papers its z is {best['control_z_cell']:.2f}, a gain there above the nulls is a failure signature)."
                  if best is not None else "No eligible setting was run."),
                 f"The keep rule ({kept['rule']}) kept {kept['n_kept']} settings for the next run (kept_settings.json"
                 + (f"; {kept['note']}" if kept["note"] else "") + (f"; nothing kept: {kept['reason']}" if kept["reason"] else "")
                 + f"); {len(signs)} rows set +v next to -v in {sign_file(mode)}."]
    card = runs.write_run_card(run_dir, status="complete", n_papers=len(groups), n_target_papers=n_targets, n_papers_by_group=counts,
                               n_settings=n_settings, mode=mode, n_kept=kept["n_kept"], kept_reason=kept["reason"], keep_note=kept["note"],
                               one_line_result=one_line, result_sentences=sentences)
    _write_readme(run_dir, card, mode, summary, signs, metric)
    return summary, kept


def _write_readme(run_dir: Path, card: dict, mode: str, summary: pd.DataFrame, signs: pd.DataFrame, metric: str) -> None:
    top = summary[summary["metric"] == metric].sort_values(["z_cell", "effect"], ascending=False).head(20)
    cols = ["setting_id", "eligible", "n", "mean", "effect", "z_cell", "z_pooled", "rank_in_cell", "beats_all_controls", "above_bar",
            "control_z_cell"]
    sign = signs[signs["metric"] == metric].sort_values("difference", ascending=False).head(20)
    lines = [f"# Run `{card['run_id']}` -- Step 3: steering ({mode})", "",
             "Written by the code (`elm.stages.steer.report`). Settings are in `run.json` and `grid.json`; the vectors come from",
             "the vectors runs in `upstream_runs`. Every file and column is defined in `src/elm/stages/steer/README.md`.",
             f"The effects, z and the keep rule below use the TARGET papers only ({card.get('n_target_papers')} of {card.get('n_papers')});",
             f"guard and control papers have their own rows in `{summary_by_group_file(mode)}`.", "",
             "## Result in 3 sentences", ""] + [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences", []), 1)] + ["",
             f"## Top settings by `{metric}` on targets (z within the cell; -v rows are not eligible)", "", "```",
             top[cols].round(4).to_string(index=False) if len(top) else "(nothing)", "```", "",
             f"## +v against -v by `{metric}` on targets (`{sign_file(mode)}`)", "", "```",
             sign[["setting_id", "n", "effect_plus", "effect_minus", "difference"]].round(4).to_string(index=False) if len(sign) else "(no -v was run)",
             "```", ""]
    (run_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
