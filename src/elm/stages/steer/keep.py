"""The keep rules of a steer run (``grid.keep``, on top of base.yaml -> steer.keep: one source of the defaults,
every key checked): which settings go on to the next run, from the selection table (summary_<mode>.csv, the
known papers) of report.py.

``top`` keeps eligible settings (real, +v) inside the ``top_cells`` cells ranked by their best z_cell, the
``top_settings`` best by z_cell (``beats_all_controls: true`` filters on that column; off by default);
``spread`` keeps, from the eligible settings' ranking by effect, the k_top best, k_middle around the
median and k_bottom worst, plus k_controls controls spread over the controls' ranking (the proxy check;
the bar is not enforced there, the check needs the whole range). ``require_above_bar: true`` (plan v3
section 7, screen B only) enforces the bar: only eligible settings whose effect exceeds the largest effect
any of their own controls (results.own_controls: random, and shuffled of their method) reached in any cell may
be kept by ``top`` (with ``spread`` they alone would enter the top band; the middle and bottom bands span every
eligible setting). A kept setting carries its rank by effect among the eligible settings and controls, its
``bar`` and ``above_bar``; kept_settings.json records the bar per method. The keep metric must be one the
run's mode measures (results.METRICS): another is refused before the model is loaded (``check_keep``). The
``note`` says when a band of ``spread`` came out empty (no control ran; every setting already in an earlier
band); when nothing is kept the ``reason`` says why (report.py prints the WARNING).
"""

from __future__ import annotations

import math

import pandas as pd

from ...authorship.metrics.panel import better_sign
from ...common.config import ConfigError, check_keys, load_config
from ...common.files import spaced_indexes
from .results import BASELINE, CONTROL_KINDS, METRICS, SETTING_KEYS, SUMMARY_COLUMNS

TOP, SPREAD = KEEP_RULES = ("top", "spread")
KEEP_KEYS = ("rule", "metric", "beats_all_controls", "require_above_bar", "top_cells", "top_settings", "k_top",
             "k_middle", "k_bottom", "k_controls")   # base.yaml steer.keep holds every one: the defaults
BANDS = ("top", "middle", "bottom", "control")      # which part of the ranking a spread-kept setting comes from
BAND_SIZES = {"top": "k_top", "middle": "k_middle", "bottom": "k_bottom", "control": "k_controls"}   # the rule's key per band
KEPT_EXTRA = ("effect", "z_cell", "z_pooled", "rank", "band", "bar", "above_bar")
NO_KNOWN = "no known paper in the run: the selection table is empty"


def keep_rule(keep: dict | None) -> dict:
    """The run's keep rule: base.yaml steer.keep with the experiment's ``grid.keep`` on top, both checked
    (KEEP_KEYS) and the rule's name known."""
    base = check_keys(load_config()["steer"]["keep"], KEEP_KEYS, "config/base.yaml steer.keep")
    rule = {**base, **check_keys(keep, KEEP_KEYS, "grid.keep of the steer experiment")}
    if rule["rule"] not in KEEP_RULES:
        raise ConfigError(f"keep.rule must be one of {KEEP_RULES}, got {rule['rule']!r}")
    return rule


def check_keep(rule: dict, mode: str) -> str:
    """The keep metric of a merged rule, refused (ConfigError) unless the mode measures it (audit STE-F13: a typo,
    or ``margin_all`` asked of a first_name run, used to be found after the model load or replaced silently) and a
    larger value of it is better (Gemini audit AC-1, 2026-11-30: the rules rank by the largest effect and z; HR2,
    H, U and n_names are refused)."""
    if rule.get("metric") not in METRICS[mode]:
        raise ConfigError(f"keep.metric {rule.get('metric')!r} is not measured in mode {mode!r}: name one of {METRICS[mode]}")
    if better_sign(rule["metric"]) != 1:
        raise ConfigError(f"keep.metric {rule['metric']!r} is not larger-is-better (authorship/metrics/panel.better_sign): "
                          "the keep rules rank by the largest effect and z, so they would keep the worst settings")
    return rule["metric"]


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
            against = f"the best effect of its own controls {bar:.4g}" if not math.isnan(bar) else "the bar (no control ran)"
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


def _bars(rows: pd.DataFrame) -> dict[str, float | None]:
    """``{method: bar}`` of the eligible settings of a metric's rows (each method against its own controls)."""
    if not len(rows):
        return {}
    eligible = rows[rows["eligible"].astype(bool)]
    return {str(m): (None if pd.isna(g["bar"].iloc[0]) else float(g["bar"].iloc[0])) for m, g in eligible.groupby("method")}


def keep_settings(summary: pd.DataFrame, keep: dict | None, mode: str) -> dict:
    """The settings the run keeps for the next run (``kept_settings.json``): the rule's choice (``keep_rule``)
    among the eligible settings (and, for ``spread``, the controls) of the keep metric on the known papers, each
    with its effect, z, rank by effect, bar, ``above_bar`` and, for ``spread``, its band; plus the bar per method,
    the count kept, the ``reason`` when nothing is kept and the ``note`` (a band of ``spread`` is empty; several
    notes joined by "; "; None without any)."""
    rule = keep_rule(keep)
    metric = check_keep(rule, mode)
    rows = summary[summary["metric"] == metric] if len(summary) else summary
    ranked = _ranked(rows) if len(rows) else _empty([*SUMMARY_COLUMNS, "rank", "band"])
    pool, reason = (_pool(ranked, rule) if len(rows) else
                    (ranked, NO_KNOWN if not len(summary) else f"no row of metric {metric!r} in the selection table"))
    notes = []
    if rule["rule"] == SPREAD:
        t, band_notes = _keep_spread(ranked, pool, rule)
        notes += band_notes
    else:
        t = _keep_top(pool, rule)
    if t.empty and reason is None:
        reason = "the rule kept nothing (top_settings or the band sizes are 0)"
    cols = [*SETTING_KEYS, *KEPT_EXTRA]
    return {"mode": mode, "metric": metric, "note": "; ".join(notes) or None, "rule": rule, "bar": _bars(rows),
            "n_kept": int(len(t)), "reason": reason if t.empty else None,
            "settings": [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()}
                         for r in t[cols].to_dict("records")]}
