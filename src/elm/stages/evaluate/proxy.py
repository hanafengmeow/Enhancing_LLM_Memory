"""The proxy check (plan v3 section 5; run sheet segment 3b): does the fast score S2 (``margin_all`` of the
score mode) rank settings the way full generation does? Its input is a steer run of mode answers that
continued a score run (``from_run``): the settings that run kept with the spread rule (top, middle and
bottom real settings and controls, so the S2 effects cover the whole range). Per kept setting: the S2
effect recomputed from the score run's shards on the papers of the answers run, its rank in the score
run, and the generation deltas against the baseline (Info, H, the number of names, FA@1, the first name
is any true author) as means over those papers. Over the settings: the Spearman rank correlation between
the S2 effect and each delta (every setting, controls included: they widen the range), and whether the
top ``k_top`` REAL settings by S2 hold the top ``k_top_delta`` real settings by delta Info (controls are
excluded from the top condition: the question is which real vectors the screen would pick). The
pre-registered rule (README): the correlation with delta Info is at least ``min_correlation`` and the
top condition holds -> the screens select on S2; otherwise on the first-name generation score (mode
first_name, any_true_first). When the deltas have (near-)zero spread no setting changed generation at
all: the rule cannot be read, the selector is first_name with ``reason`` "no spread", and a correlation
that cannot be computed is null (strict JSON, never NaN).
"""

from __future__ import annotations

import math

import pandas as pd

from ..steer.results import BASELINE, FIRST_NAME, SCORE
from ..vectors.results import REAL
from .results import PROXY_COLUMNS, PROXY_DELTAS
from .stats import spearman

S2_METRIC = "margin_all"                   # the fast score the screens would select on
S3_METRIC = "any_true_first"               # the first-name generation score they select on otherwise
DEFAULT_RULE = {"k_top": 4, "k_top_delta": 2, "min_correlation": 0.5, "delta": "d_info"}
SELECTORS = {True: {"mode": SCORE, "metric": S2_METRIC}, False: {"mode": FIRST_NAME, "metric": S3_METRIC}}
DELTA_NAMES = {"d_info": "delta Info", "d_h": "delta H", "d_n_names": "delta n_names", "d_fa1": "delta FA@1",
               "d_first_is_any_true": "first_is_any_true gain"}
NO_SPREAD, BY_RULE = "no spread", "rule"   # proxy_rule.json -> reason: why the selector is what it is
SPREAD_TOLERANCE = 1e-6                    # a range of the rule's delta below this: no setting changed generation


def _finite(x) -> float | None:
    """A number for JSON: None for NaN (strict JSON has no NaN)."""
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def proxy_table(run: str, score_run: str, papers: pd.DataFrame, kept: dict, s2: pd.DataFrame) -> pd.DataFrame:
    """One row per setting the score run kept that the answers run holds (PROXY_COLUMNS). ``papers`` = the
    evaluate stage's per-paper rows of the answers run (their ``d_<metric>`` columns, empty on baseline
    rows); ``kept`` = the score run's kept_settings.json (rank, band); ``s2`` = steer results.score_effects
    of the score run on the same papers (its ``margin_all`` effect)."""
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
                     "rank": s.get("rank"), "s2_effect": float(effects.get(sid, math.nan)), "n_papers": int(counts.get(sid, 0)),
                     **{d: float(means.at[sid, d]) for d in cols}})
    return pd.DataFrame(rows, columns=list(PROXY_COLUMNS))


def proxy_outcome(table: pd.DataFrame, rule: dict | None) -> dict:
    """The rule on the table (PROXY_RULE_KEYS): the Spearman correlation between the S2 effect and every
    delta (every setting), the top ``k_top`` real settings by S2 and the top ``k_top_delta`` real settings
    by the rule's delta (``d_info``), whether the second set lies inside the first, whether the
    correlation reaches ``min_correlation``, the spread (range) of the rule's delta, the selector the
    screens use (SELECTORS) and the reason (``rule``, or ``no spread`` when the deltas' range is below
    SPREAD_TOLERANCE: then the selector is first_name whatever the rule says)."""
    r = {**DEFAULT_RULE, **(rule if isinstance(rule, dict) else {})}
    k, kd, delta = int(r["k_top"]), int(r["k_top_delta"]), str(r["delta"])
    corr = {d: _finite(spearman(table["s2_effect"], table[d])) if len(table) else None for d in PROXY_DELTAS}
    values = pd.to_numeric(table[delta], errors="coerce").dropna() if len(table) else pd.Series(dtype=float)
    spread = float(values.max() - values.min()) if len(values) > 1 else 0.0
    no_spread = spread <= SPREAD_TOLERANCE
    real = table[table["kind"] == REAL] if len(table) else table
    top_s2 = real.sort_values("s2_effect", ascending=False, na_position="last", kind="stable").head(k)["setting_id"].tolist()
    top_delta = real.dropna(subset=[delta]).sort_values(delta, ascending=False, kind="stable").head(kd)["setting_id"].tolist()
    top_ok = bool(top_delta) and set(top_delta) <= set(top_s2) and not no_spread
    c = corr.get(delta)
    corr_ok = bool(c is not None and c >= float(r["min_correlation"])) and not no_spread
    s2 = top_ok and corr_ok
    name = DELTA_NAMES.get(delta, delta)
    line = (f"top-{k} by S2 contains the top-{kd} by {name}: {'yes' if top_ok else 'no'}"
            + (f" (no spread of {name}: no setting changed generation)" if no_spread else ""))
    return {"rule": r, "n_settings": int(len(table)), "n_real": int(len(real)), "spread": spread, "spearman": corr,
            "top_by_s2": top_s2, "top_by_delta": top_delta, "top_condition": top_ok, "correlation_ok": corr_ok,
            "s2_is_selector": s2, "selector": SELECTORS[s2], "reason": NO_SPREAD if no_spread else BY_RULE, "line": line}
