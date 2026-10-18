"""The proxy check (plan v3 sections 5 and 7; run sheet segment 3b): does the fast score S2 (``margin_all`` of the
score mode) rank settings the way full generation does? Its input is a steer run of mode answers that
continued a score run (``from_run``): the settings that run kept with the spread rule (top, middle and
bottom real settings and controls, so the S2 effects cover the whole range). Per kept setting: the S2
effect recomputed from the score run's shards on the known papers of the answers run, its z within the
cell (``z_cell`` of the score run's kept settings: the effect minus the mean of the cell's controls, over
their spread, as the screens rank), its rank in the score run, and the generation deltas against the
baseline (Info, H, the number of names, FA@1, the first name is any true author) as means over those papers.

The rule is applied to the z ranking, the screens' ranking, and decides (user 2026-10-14, audit STE-F2: the
effect ranking and the z ranking differ when the controls' spread differs between layers): the Spearman rank
correlation between z and each delta (every setting, controls included: they widen the range), and whether
the top ``k_top`` REAL settings by z hold the top ``k_top_delta`` real settings by delta Info (controls are
excluded from the top condition: the question is which real vectors the screen would pick). The same two
numbers for the raw S2 effect are reported next to them. The pre-registered rule (README; its values
``k_top``, ``k_top_delta``, ``min_correlation`` and ``delta`` are written in
config/experiments/evaluate_v3_proxy.yaml and nowhere else, ``read_rule``): the correlation with delta Info
is at least ``min_correlation`` and the top condition holds -> the screens select on S2; otherwise on the
first-name generation score (mode first_name, first_is_any_true). When the deltas have (near-)zero spread no
setting changed generation at all: the rule cannot be read, the selector is first_name with ``reason`` "no
spread", and a correlation that cannot be computed is null (strict JSON, never NaN).

Worked example (test_proxy.py): setting a sits in a cell whose random controls spread widely (effect 1.0,
z 1.0), b and c in tight cells (effects 0.6 and 0.5, z 6 and 5); generation gains most under b and c. By z the
top-2 are b and c and the correlation with delta Info is 0.66: S2 is the selector. By the raw effect the
top-2 are a and b and the correlation is 0.14: reported next to it, it decides nothing.
"""

from __future__ import annotations

import math

import pandas as pd

from ...authorship.metrics.margins import MARGIN_KEYS
from ...authorship.metrics.panel import PANEL_METRICS
from ...common.config import ConfigError, check_keys
from ...common.runs import UpstreamError
from ..steer.results import BASELINE, FIRST_NAME, SCORE
from ..vectors.results import REAL
from .results import PROXY_COLUMNS, PROXY_DELTAS
from .stats import spearman

# The two selectors as their owners name them (``.index`` fails at import if an owner drops the name): S2, the
# fast score's margin over all positions (authorship/metrics/margins.py), and S3, "the first name written is any
# true author" (the answer panel, authorship/metrics/panel.py; the steer stage's first_name mode writes it).
S2_METRIC = MARGIN_KEYS[MARGIN_KEYS.index("margin_all")]
S3_METRIC = PANEL_METRICS[PANEL_METRICS.index("first_is_any_true")]
PROXY_KEYS = ("k_top", "k_top_delta", "min_correlation", "delta")    # the rule of grid.proxy, every key written out
SELECTORS = {True: {"mode": SCORE, "metric": S2_METRIC}, False: {"mode": FIRST_NAME, "metric": S3_METRIC}}
DELTA_NAMES = {"d_info": "delta Info", "d_h": "delta H", "d_n_names": "delta n_names", "d_fa1": "delta FA@1",
               "d_first_is_any_true": "first_is_any_true gain"}
RANKINGS = {"z": "s2_z_cell", "effect": "s2_effect"}   # proxy_rule.json's suffix -> the proxy.csv column ranked; z decides
NO_SPREAD, BY_RULE = "no spread", "rule"   # proxy_rule.json -> reason: why the selector is what it is
SPREAD_TOLERANCE = 1e-6                    # a range of the rule's delta below this: no setting changed generation
SAME_EFFECT = 1e-9                         # relative difference under which two S2 effects of one setting are the same number


def _finite(x) -> float | None:
    """A number for JSON: None for NaN (strict JSON has no NaN)."""
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def _num(x) -> float:
    """A kept setting's number (None or missing in kept_settings.json: NaN)."""
    try:
        return math.nan if x is None or isinstance(x, bool) else float(x)
    except (TypeError, ValueError):
        return math.nan


def proxy_table(run: str, score_run: str, papers: pd.DataFrame, kept: dict, s2: pd.DataFrame) -> pd.DataFrame:
    """One row per setting the score run kept that the answers run holds (PROXY_COLUMNS). ``papers`` = the
    evaluate stage's per-paper rows of the answers run's known papers (their ``d_<metric>`` columns, empty on
    baseline rows); ``kept`` = the score run's kept_settings.json (rank, band, and ``z_cell``: the S2 effect's
    z within its cell on the score run's known papers, the screens' ranking); ``s2`` = steer results.score_effects of
    the score run on the same papers (its ``margin_all`` effect)."""
    cols = list(PROXY_DELTAS)
    deltas = papers[cols].apply(pd.to_numeric, errors="coerce").assign(setting_id=papers["setting_id"].values)
    means = deltas.groupby("setting_id")[cols].mean()
    counts = deltas.groupby("setting_id")["d_info"].count()
    effects = s2[s2["metric"] == S2_METRIC].drop_duplicates("setting_id").set_index("setting_id")["effect"]
    rows = []
    for s in kept.get("settings", []):
        sid = s["setting_id"]
        if sid == BASELINE or sid not in means.index:
            continue
        rows.append({"run": run, "score_run": score_run, "setting_id": sid, "kind": s.get("kind"), "band": s.get("band"),
                     "rank": s.get("rank"), "s2_effect": float(effects.get(sid, math.nan)), "s2_z_cell": _num(s.get("z_cell")),
                     "n_papers": int(counts.get(sid, 0)), **{d: float(means.at[sid, d]) for d in cols}})
    return pd.DataFrame(rows, columns=list(PROXY_COLUMNS))


def check_same_papers(table: pd.DataFrame, kept: dict) -> None:
    """Refuse (UpstreamError) a proxy check whose two runs did not hold the same known papers, or whose score run
    kept its settings by another metric than S2: the z within the cell comes from the score run's kept settings
    (its known papers, its keep metric), the S2 effects and the deltas from the answers run's known papers. The S2
    effect recomputed on the answers run's known papers equals the effect the score run kept (to SAME_EFFECT) exactly
    when the papers are the same: both experiment files name the same 100 known tune papers, a smoke test the same
    --limit in both runs."""
    if kept.get("metric") not in (None, S2_METRIC):
        raise UpstreamError(f"the proxy check reads S2 ({S2_METRIC}) from the score run's kept settings, but that run kept "
                            f"them by {kept.get('metric')!r}: its z_cell is not S2's (keep.metric: {S2_METRIC})")
    kept_effect = {s.get("setting_id"): _num(s.get("effect")) for s in kept.get("settings", [])}
    differ = []
    for sid, e in zip(table["setting_id"], table["s2_effect"]):
        k = kept_effect.get(sid, math.nan)
        same = (math.isnan(e) and math.isnan(k)) or (not math.isnan(e) and not math.isnan(k)
                                                      and abs(e - k) <= SAME_EFFECT * max(1.0, abs(e), abs(k)))
        if not same:
            differ.append(f"{sid}: {e:.6g} here, {k:.6g} in the score run")
    if differ:
        raise UpstreamError("the proxy answers run's known papers are not the score run's: the S2 effects recomputed on "
                            f"them differ from the kept ones ({'; '.join(differ[:3])}{' ...' if len(differ) > 3 else ''}), so "
                            "z within the cell (score run) and the deltas (answers run) would describe different papers; "
                            "run both with the same papers (and the same --limit in a smoke test)")


def read_rule(value, where: str = "grid.proxy") -> dict | None:
    """The proxy rule of an experiment's ``grid.proxy``: every key of PROXY_KEYS and no other (common.config.check_keys),
    ``delta`` one of PROXY_DELTAS, ``k_top`` and ``k_top_delta`` whole numbers of at least 1, ``min_correlation``
    a number in [-1, 1]; or None when no proxy check is asked (absent, null or false). The values are written in
    the experiment file only (evaluate_v3_proxy.yaml; plan v3 section 7: the rule was fixed before the check), so
    ``true`` without them is refused (ConfigError) rather than filled from a default in code."""
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: write the rule out, {{{', '.join(f'{k}: ...' for k in PROXY_KEYS)}}} "
                          f"(config/experiments/evaluate_v3_proxy.yaml), not {value!r}")
    rule = check_keys(value, PROXY_KEYS, where)
    missing = [k for k in PROXY_KEYS if k not in rule]
    if missing:
        raise ConfigError(f"{where}: the rule lacks {missing}; every key of {PROXY_KEYS} is written out")
    if rule["delta"] not in PROXY_DELTAS:
        raise ConfigError(f"{where}: delta must be one of {PROXY_DELTAS}, got {rule['delta']!r}")
    for k in ("k_top", "k_top_delta"):
        if isinstance(rule[k], bool) or not isinstance(rule[k], int) or rule[k] < 1:
            raise ConfigError(f"{where}: {k} must be a whole number of at least 1, got {rule[k]!r}")
    c = rule["min_correlation"]
    if isinstance(c, bool) or not isinstance(c, (int, float)) or not -1 <= c <= 1:
        raise ConfigError(f"{where}: min_correlation must be a number in [-1, 1], got {c!r}")
    return {k: rule[k] for k in PROXY_KEYS}


def _ranked(table: pd.DataFrame, real: pd.DataFrame, column: str, rule: dict, top_delta: list[str], no_spread: bool) -> dict:
    """The rule's two numbers on one ranking (``column``: s2_z_cell or s2_effect): the Spearman correlation with
    every delta, the top ``k_top`` real settings (largest first; ties by the S2 effect, as the screens break them;
    NaN last), whether they hold ``top_delta``, whether the correlation with the rule's delta reaches
    ``min_correlation`` (both false without spread)."""
    corr = {d: _finite(spearman(table[column], table[d])) if len(table) else None for d in PROXY_DELTAS}
    order = [column] if column == RANKINGS["effect"] else [column, RANKINGS["effect"]]
    top = real.sort_values(order, ascending=False, na_position="last", kind="stable").head(int(rule["k_top"]))["setting_id"].tolist()
    c = corr.get(rule["delta"])
    return {"spearman": corr, "top_by_s2": top, "top_condition": bool(top_delta) and set(top_delta) <= set(top) and not no_spread,
            "correlation_ok": bool(c is not None and c >= float(rule["min_correlation"])) and not no_spread}


def proxy_outcome(table: pd.DataFrame, rule: dict) -> dict:
    """The rule on the table (PROXY_RULE_KEYS): the top ``k_top_delta`` real settings by the rule's delta
    (``d_info``) and, on each ranking (``_z``: z within the cell, which decides; ``_effect``: the raw S2 effect,
    reported), the Spearman correlations, the top ``k_top`` real settings, whether they hold the first set and
    whether the correlation reaches ``min_correlation``; the spread (range) of the rule's delta, the selector the
    screens use (SELECTORS) and the reason (``rule``, or ``no spread`` when the deltas' range is below
    SPREAD_TOLERANCE: then the selector is first_name whatever the rule says)."""
    r = read_rule(rule, "the proxy rule")
    if r is None:
        raise ConfigError("the proxy check needs its rule (grid.proxy)")
    k, kd, delta = int(r["k_top"]), int(r["k_top_delta"]), str(r["delta"])
    values = pd.to_numeric(table[delta], errors="coerce").dropna() if len(table) else pd.Series(dtype=float)
    spread = float(values.max() - values.min()) if len(values) > 1 else 0.0
    no_spread = spread <= SPREAD_TOLERANCE
    real = table[table["kind"] == REAL] if len(table) else table
    top_delta = real.dropna(subset=[delta]).sort_values(delta, ascending=False, kind="stable").head(kd)["setting_id"].tolist()
    by = {name: _ranked(table, real, column, r, top_delta, no_spread) for name, column in RANKINGS.items()}
    s2 = by["z"]["top_condition"] and by["z"]["correlation_ok"]
    name = DELTA_NAMES.get(delta, delta)
    yes = {True: "yes", False: "no"}
    line = (f"top-{k} by S2 (z within the cell) contains the top-{kd} by {name}: {yes[by['z']['top_condition']]}; "
            f"by the raw S2 effect: {yes[by['effect']['top_condition']]}"
            + (f" (no spread of {name}: no setting changed generation)" if no_spread else ""))
    out = {"rule": r, "n_settings": int(len(table)), "n_real": int(len(real)), "spread": spread, "top_by_delta": top_delta}
    for suffix in RANKINGS:                                     # spearman_z, top_by_s2_z, ..., then the same _effect
        out.update({f"{key}_{suffix}": value for key, value in by[suffix].items()})
    return {**out, "s2_is_selector": s2, "selector": SELECTORS[s2], "reason": NO_SPREAD if no_spread else BY_RULE, "line": line}
