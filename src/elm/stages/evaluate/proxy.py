"""The proxy check (plan v3 section 5; run sheet segment 3b): does the fast score S2 (``margin_all`` of the
score mode) rank settings the way full generation does? Its input is a steer run of mode answers that
continued a score run (``from_run``): the settings that run kept with the spread rule (top, middle and
bottom real settings and controls, so the S2 effects cover the whole range). Per kept setting: the S2
effect recomputed from the score run's shards on the papers of the answers run, its rank in the score
run, and the generation deltas against the baseline (Info, H, the number of names, FA@1, the first name
is any true author) as means over those papers. Over the settings: the Spearman rank correlation between
the S2 effect and each delta, and whether the top ``k_top`` settings by S2 hold the top ``k_top_delta`` by
delta Info. The pre-registered rule (README): the correlation with delta Info is at least
``min_correlation`` and the top condition holds -> the screens select on S2; otherwise on the first-name
generation score (mode first_name, any_true_first).
"""

from __future__ import annotations

import math

import pandas as pd

from ..steer.results import BASELINE, FIRST_NAME, SCORE
from .results import PROXY_COLUMNS, PROXY_DELTAS
from .stats import spearman

S2_METRIC = "margin_all"                   # the fast score the screens would select on
S3_METRIC = "any_true_first"               # the first-name generation score they select on otherwise
DEFAULT_RULE = {"k_top": 4, "k_top_delta": 2, "min_correlation": 0.5, "delta": "d_info"}
SELECTORS = {True: {"mode": SCORE, "metric": S2_METRIC}, False: {"mode": FIRST_NAME, "metric": S3_METRIC}}
DELTA_NAMES = {"d_info": "delta Info", "d_h": "delta H", "d_n_names": "delta n_names", "d_fa1": "delta FA@1",
               "d_first_is_any_true": "first_is_any_true gain"}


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
    delta, the top ``k_top`` settings by S2 and the top ``k_top_delta`` by the rule's delta (``d_info``),
    whether the second set lies inside the first, whether the correlation reaches ``min_correlation``,
    and the selector the screens use (SELECTORS)."""
    r = {**DEFAULT_RULE, **(rule if isinstance(rule, dict) else {})}
    k, kd, delta = int(r["k_top"]), int(r["k_top_delta"]), str(r["delta"])
    corr = {d: spearman(table["s2_effect"], table[d]) if len(table) else math.nan for d in PROXY_DELTAS}
    top_s2 = table.sort_values("s2_effect", ascending=False, na_position="last", kind="stable").head(k)["setting_id"].tolist()
    top_delta = table.dropna(subset=[delta]).sort_values(delta, ascending=False, kind="stable").head(kd)["setting_id"].tolist()
    top_ok = bool(top_delta) and set(top_delta) <= set(top_s2)
    c = corr.get(delta, math.nan)
    corr_ok = bool(not math.isnan(c) and c >= float(r["min_correlation"]))
    s2 = top_ok and corr_ok
    return {"rule": r, "n_settings": int(len(table)), "spearman": corr, "top_by_s2": top_s2, "top_by_delta": top_delta,
            "top_condition": top_ok, "correlation_ok": corr_ok, "s2_is_selector": s2, "selector": SELECTORS[s2],
            "line": f"top-{k} by S2 contains the top-{kd} by {DELTA_NAMES.get(delta, delta)}: {'yes' if top_ok else 'no'}"}
