"""The keep rules of a steer run (``keep`` of the grid; base.yaml gives the default): which settings go
on to the next run, from the selection table (summary_<mode>.csv, the target papers) of report.py.

``top`` keeps eligible settings (real, +v) inside the ``top_cells`` cells ranked by their best z_cell, the
``top_settings`` best by z_cell (``beats_all_controls: true`` filters on that column; off by default);
``spread`` keeps, from the eligible settings' ranking by effect, the k_top best, k_middle around the
median and k_bottom worst, plus k_controls controls spread over the controls' ranking (the proxy check;
the bar is not enforced there, the check needs the whole range). ``require_above_bar: true`` (plan v3
section 7, screen B only) enforces the bar: only eligible settings whose effect exceeds the largest effect
any control reached in any cell may be kept by ``top`` (with ``spread`` they alone would enter the top
band; the middle and bottom bands span every eligible setting). A kept setting carries its rank by effect
among the eligible settings and controls and ``above_bar``; kept_settings.json records the bar. The ``note``
says when a keep metric the mode does not have (``margin_all`` asked of a first_name run) fell back to the
mode's first metric, and when a band of ``spread`` came out empty (no control ran; every setting already in
an earlier band); when nothing is kept the ``reason`` says why (report.py prints the WARNING).
"""

from __future__ import annotations

import math

import pandas as pd

from ...authorship.metrics.panel import PANEL_METRICS
from ...common.files import spaced_indexes
from .results import ANSWERS, BASELINE, FIRST_NAME, SCORE, SETTING_KEYS, SUMMARY_COLUMNS
from .settings import CONTROL_KINDS

METRICS = {
    SCORE: ("margin_all", "margin_pos1", "margin_any_first", "own_margin"),
    FIRST_NAME: ("any_true_first", "fa1"),
    ANSWERS: PANEL_METRICS,            # the panel's measures (authorship/metrics/panel.py), Info first
}
TOP, SPREAD = KEEP_RULES = ("top", "spread")
BANDS = ("top", "middle", "bottom", "control")      # which part of the ranking a spread-kept setting comes from
BAND_SIZES = {"top": "k_top", "middle": "k_middle", "bottom": "k_bottom", "control": "k_controls"}   # the rule's key per band
DEFAULT_KEEP = {"rule": TOP, "metric": None, "beats_all_controls": False, "require_above_bar": False, "top_cells": 16,
                "top_settings": None, "k_top": 4, "k_middle": 4, "k_bottom": 4, "k_controls": 4}
KEPT_EXTRA = ("effect", "z_cell", "z_pooled", "rank", "band", "above_bar")
NO_TARGETS = "no target paper in the run: the selection table is empty"


def _empty(columns) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


def _ranked(t: pd.DataFrame) -> pd.DataFrame:
    """The eligible settings and the controls of one metric, ranked by effect (1 = the largest; NaN effects
    last); the baseline and the -v settings are left out."""
    t = t[(t["setting_id"] != BASELINE) & (t["eligible"].astype(bool) | t["kind"].isin(CONTROL_KINDS))]
    t = t.sort_values("effect", ascending=False, na_position="last", kind="stable").copy()
    t["rank"] = range(1, len(t) + 1)
    t["band"] = None
    return t


def _pool(ranked: pd.DataFrame, rule: dict) -> tuple[pd.DataFrame, str | None]:
    """The eligible settings a rule may keep (or, for ``spread``, put in its top band) after the optional
    filters ``beats_all_controls`` and ``require_above_bar``, and the reason when none is left."""
    t = ranked[ranked["eligible"].astype(bool)]
    if t.empty:
        return t, "no eligible setting (a real vector pushed as +v) in the run"
    if rule.get("beats_all_controls"):
        t = t[t["beats_all_controls"].astype(bool)]
        if t.empty:
            return t, "no eligible setting beats all the controls of its cell (keep.beats_all_controls)"
    if rule.get("require_above_bar"):
        best, t = t.iloc[0], t[t["above_bar"].astype(bool)]
        if t.empty:
            bar = best["bar"]
            against = f"the best control effect {bar:.4g}" if not math.isnan(bar) else "the bar (no control ran)"
            return t, f"no eligible setting is above the bar (keep.require_above_bar): the best real effect {best['effect']:+.4g} does not exceed {against}"
    return t, None


def _keep_top(pool: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Settings of ``pool`` inside the ``top_cells`` cells ranked by their best z_cell, the ``top_settings``
    best by z_cell (ties by effect)."""
    t = pool.copy()
    if rule.get("top_cells") and len(t):
        t["cell"] = list(zip(t["layer"], t["alpha"], t["position"]))
        best = t.groupby("cell")["z_cell"].max().sort_values(ascending=False)
        t = t[t["cell"].isin(best.index[: int(rule["top_cells"])])].drop(columns="cell")
    t = t.sort_values(["z_cell", "effect"], ascending=False, na_position="last", kind="stable")
    return t.head(int(rule["top_settings"])) if rule.get("top_settings") else t


def _keep_spread(ranked: pd.DataFrame, pool: pd.DataFrame, rule: dict) -> tuple[pd.DataFrame, list[str]]:
    """From the eligible settings' ranking by effect: the k_top best of ``pool`` (every eligible setting,
    or those above the bar), k_middle around the median rank and k_bottom worst of all eligible settings
    (a setting counts once when they overlap), then k_controls controls spread evenly over the controls'
    ranking (the first and the last included). Also the notes: one per band that was asked for (k > 0)
    and came out empty, saying why (nothing to take, or every setting already in an earlier band)."""
    real, controls = ranked[ranked["eligible"].astype(bool)], ranked[ranked["kind"].isin(CONTROL_KINDS)]
    k_top, k_middle, k_bottom, k_controls = (int(rule[k]) for k in ("k_top", "k_middle", "k_bottom", "k_controls"))
    centre = (len(real) - 1) // 2
    start = max(0, min(centre - k_middle // 2, len(real) - k_middle))
    picks = [(pool.head(k_top), "top"), (real.iloc[start:start + k_middle] if k_middle > 0 else real.iloc[:0], "middle"),
             (real.tail(k_bottom) if k_bottom > 0 else real.iloc[:0], "bottom"),
             (controls.iloc[spaced_indexes(len(controls), k_controls)] if k_controls > 0 and len(controls) else controls.iloc[:0], "control")]
    parts, seen, notes = [], set(), []
    for part, band in picks:
        new = part[~part["setting_id"].isin(seen)].copy()
        if new.empty and int(rule[BAND_SIZES[band]]) > 0:
            why = "every setting already in an earlier band" if len(part) else ("no control ran" if band == "control" else "no eligible setting to take")
            notes.append(f"spread: the {band} band is empty ({why})")
        new["band"] = band
        seen |= set(new["setting_id"])
        parts.append(new)
    return pd.concat(parts), notes


def keep_metric(keep: dict | None, mode: str) -> tuple[str, str | None]:
    """``(metric, note)``: the keep metric of the rule, or the mode's first metric when the rule names none
    or names one the mode does not measure (then ``note`` says so)."""
    asked = (keep or {}).get("metric") or METRICS[mode][0]
    if asked in METRICS[mode]:
        return asked, None
    return METRICS[mode][0], f"keep metric {asked!r} does not exist in mode {mode!r}: {METRICS[mode][0]!r} used instead"


def keep_settings(summary: pd.DataFrame, keep: dict | None, mode: str) -> dict:
    """The settings the run keeps for the next run (``kept_settings.json``): the rule's choice among the
    eligible settings (and, for ``spread``, the controls) of the keep metric on the target papers, each
    with its effect, z, rank by effect, ``above_bar`` and, for ``spread``, its band; plus the bar, the
    count kept, the ``reason`` when nothing is kept and the ``note`` (the metric fell back; a band of
    ``spread`` is empty; several notes joined by "; "; None without any)."""
    rule = {**DEFAULT_KEEP, **(keep or {})}
    if rule["rule"] not in KEEP_RULES:
        raise ValueError(f"keep.rule must be one of {KEEP_RULES}, got {rule['rule']!r}")
    metric, metric_note = keep_metric(rule, mode)
    rows = summary[summary["metric"] == metric] if len(summary) else summary
    ranked = _ranked(rows) if len(rows) else _empty([*SUMMARY_COLUMNS, "rank", "band"])
    bar = float(rows["bar"].iloc[0]) if len(rows) and pd.notna(rows["bar"].iloc[0]) else None
    pool, reason = (_pool(ranked, rule) if len(rows) else
                    (ranked, NO_TARGETS if not len(summary) else f"no row of metric {metric!r} in the selection table"))
    notes = [metric_note] if metric_note else []
    if rule["rule"] == SPREAD:
        t, band_notes = _keep_spread(ranked, pool, rule)
        notes += band_notes
    else:
        t = _keep_top(pool, rule)
    if t.empty and reason is None:
        reason = "the rule kept nothing (top_settings or the band sizes are 0)"
    cols = [*SETTING_KEYS, *KEPT_EXTRA]
    return {"mode": mode, "metric": metric, "note": "; ".join(notes) or None, "rule": rule, "bar": bar, "n_kept": int(len(t)),
            "reason": reason if t.empty else None,
            "settings": [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()}
                         for r in t[cols].to_dict("records")]}
