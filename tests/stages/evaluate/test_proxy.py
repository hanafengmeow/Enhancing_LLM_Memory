"""The proxy check (elm.stages.evaluate.proxy) on toy tables: the per-setting table from the kept settings,
the S2 effects and the generation deltas; a perfect proxy gives a correlation of 1 and passes the top
condition, a reversed one gives -1 and fails; the selector the rule names."""

import json
import math

import pandas as pd
import pytest

from elm.common.config import ConfigError
from elm.stages.evaluate import proxy
from elm.stages.evaluate.results import PROXY_COLUMNS, PROXY_DELTAS, PROXY_RULE_KEYS

RULE = {"k_top": 4, "k_top_delta": 2, "min_correlation": 0.5, "delta": "d_info"}     # evaluate_v3_proxy.yaml's rule

SETTINGS = [f"s{i}" for i in range(8)]                    # s0 the best by S2 ... s7 the worst
KEPT = {"settings": [{"setting_id": s, "kind": "real" if i < 6 else "random", "band": ["top", "top", "middle", "middle", "bottom", "bottom", "control", "control"][i],
                      "rank": i + 1, "effect": 1.0 - 0.1 * i} for i, s in enumerate(SETTINGS)] + [{"setting_id": "baseline", "kind": "baseline"}]}


def _s2(effects):
    return pd.DataFrame([{"setting_id": s, "metric": "margin_all", "n": 3, "mean": 0.0, "effect": e} for s, e in effects.items()]
                        + [{"setting_id": "s0", "metric": "margin_pos1", "n": 3, "mean": 0.0, "effect": 99.0}])


def _papers(deltas, papers=("a", "b", "c")):
    """The evaluate stage's per-paper rows: every delta of a setting = its value in ``deltas`` (+ a paper offset that averages out)."""
    rows = [{"paper_id": p, "setting_id": "baseline", **{d: math.nan for d in PROXY_DELTAS}} for p in papers]
    for s, v in deltas.items():
        for i, p in enumerate(papers):
            rows.append({"paper_id": p, "setting_id": s, **{d: v * (k + 1) + (i - 1) * 0.01 for k, d in enumerate(PROXY_DELTAS)}})
    return pd.DataFrame(rows)


def test_proxy_table_joins_kept_settings_s2_and_deltas():
    effects = {s: 1.0 - 0.1 * i for i, s in enumerate(SETTINGS)}
    t = proxy.proxy_table("steer/ans", "steer/scr", _papers({s: 0.5 - 0.05 * i for i, s in enumerate(SETTINGS)}), KEPT, _s2(effects))
    assert tuple(t.columns) == PROXY_COLUMNS and t["setting_id"].tolist() == SETTINGS                    # the baseline left out
    assert t["run"].unique().tolist() == ["steer/ans"] and t["score_run"].unique().tolist() == ["steer/scr"]
    assert t["rank"].tolist() == list(range(1, 9)) and t["band"].tolist()[:2] == ["top", "top"] and t["kind"].tolist()[-1] == "random"
    assert t["s2_effect"].tolist() == pytest.approx([effects[s] for s in SETTINGS]) and (t["n_papers"] == 3).all()
    assert t["d_info"].tolist() == pytest.approx([0.5 - 0.05 * i for i in range(8)]) and t["d_h"].iloc[0] == pytest.approx(1.0)
    # a kept setting the answers run does not hold is left out; a missing S2 effect is NaN
    short = proxy.proxy_table("r", "q", _papers({"s0": 0.1, "s3": 0.2}), KEPT, _s2({"s0": 0.9}))
    assert short["setting_id"].tolist() == ["s0", "s3"] and math.isnan(short["s2_effect"].iloc[1])
    assert proxy.proxy_table("r", "q", _papers({}), KEPT, _s2({})).empty


def test_a_perfect_proxy_and_a_reversed_one():
    effects = {s: 1.0 - 0.1 * i for i, s in enumerate(SETTINGS)}
    good = proxy.proxy_table("r", "q", _papers({s: 0.5 - 0.05 * i for i, s in enumerate(SETTINGS)}), KEPT, _s2(effects))
    out = proxy.proxy_outcome(good, RULE)
    assert tuple(out) == PROXY_RULE_KEYS and out["n_settings"] == 8 and out["rule"]["delta"] == "d_info"
    assert all(out["spearman"][d] == pytest.approx(1.0) for d in PROXY_DELTAS)
    assert out["top_by_s2"] == ["s0", "s1", "s2", "s3"] and out["top_by_delta"] == ["s0", "s1"]
    assert out["top_condition"] and out["correlation_ok"] and out["s2_is_selector"]
    assert out["selector"] == {"mode": "score", "metric": "margin_all"}
    assert out["line"] == "top-4 by S2 contains the top-2 by delta Info: yes"
    bad = proxy.proxy_table("r", "q", _papers({s: 0.1 + 0.05 * i for i, s in enumerate(SETTINGS)}), KEPT, _s2(effects))
    out = proxy.proxy_outcome(bad, RULE)
    assert all(out["spearman"][d] == pytest.approx(-1.0) for d in PROXY_DELTAS) and out["top_by_delta"] == ["s5", "s4"]   # real only
    assert not out["top_condition"] and not out["correlation_ok"] and not out["s2_is_selector"]
    assert out["selector"] == {"mode": "first_name", "metric": "first_is_any_true"} and out["line"].endswith(": no")
    # the two halves of the rule are separate: a top-4 that holds the top-2 but a weak correlation elsewhere
    mixed = proxy.proxy_table("r", "q", _papers({s: v for s, v in zip(SETTINGS, [0.9, 0.8, 0.1, 0.2, 0.7, 0.6, 0.5, 0.4])}), KEPT, _s2(effects))
    out = proxy.proxy_outcome(mixed, {**RULE, "min_correlation": 0.9})
    assert out["top_condition"] and out["top_by_delta"] == ["s0", "s1"] and not out["correlation_ok"] and not out["s2_is_selector"]
    assert 0.2 < out["spearman"]["d_info"] < 0.9 and out["reason"] == "rule" and out["n_real"] == 6
    empty = proxy.proxy_outcome(mixed.iloc[:0], RULE)
    assert empty["n_settings"] == 0 and not empty["s2_is_selector"] and all(v is None for v in empty["spearman"].values())
    assert empty["spread"] == 0.0 and empty["reason"] == "no spread" and empty["selector"]["mode"] == "first_name"


def test_the_top_condition_counts_real_settings_only():
    """A control that leads on S2 and on delta Info does not fill the top sets: the question is which real
    vectors the screen would pick."""
    effects = {s: 1.0 - 0.1 * i for i, s in enumerate(SETTINGS)}
    effects["s6"] = 2.0                                                        # a random control leads on S2 ...
    deltas = {s: 0.5 - 0.05 * i for i, s in enumerate(SETTINGS)}
    deltas["s6"] = 0.9                                                         # ... and on delta Info
    out = proxy.proxy_outcome(proxy.proxy_table("r", "q", _papers(deltas), KEPT, _s2(effects)), {**RULE, "k_top": 2, "k_top_delta": 1})
    assert out["top_by_s2"] == ["s0", "s1"] and out["top_by_delta"] == ["s0"] and out["top_condition"] and out["n_real"] == 6
    assert out["n_settings"] == 8 and json.loads(json.dumps(out, allow_nan=False))["spearman"]["d_info"] == pytest.approx(out["spearman"]["d_info"])


def test_no_spread_of_the_deltas_gives_first_name_with_the_reason():
    """Every setting leaves generation unchanged (the toy model, or strengths too small): the rule cannot be
    read, the selector is first_name, the reason says no spread, and the JSON holds null, never NaN."""
    effects = {s: 1.0 - 0.1 * i for i, s in enumerate(SETTINGS)}
    flat = proxy.proxy_table("r", "q", _papers({s: 0.0 for s in SETTINGS}, papers=("a",)), KEPT, _s2(effects))
    out = proxy.proxy_outcome(flat, RULE)
    assert out["spread"] == 0.0 and out["reason"] == "no spread" and out["selector"] == {"mode": "first_name", "metric": "first_is_any_true"}
    assert not out["s2_is_selector"] and not out["top_condition"] and not out["correlation_ok"]
    assert all(v is None for v in out["spearman"].values()) and "no setting changed generation" in out["line"]
    text = json.dumps(out, allow_nan=False)                                   # strict JSON: null, no NaN
    assert "NaN" not in text and json.loads(text)["spearman"]["d_info"] is None
    tiny = proxy.proxy_table("r", "q", _papers({s: 1e-9 * i for i, s in enumerate(SETTINGS)}, papers=("a",)), KEPT, _s2(effects))
    assert proxy.proxy_outcome(tiny, RULE)["reason"] == "no spread"             # near-zero spread counts as none


def test_the_rule_is_written_out_in_full_and_checked():
    """CFG-I8: the rule's values have one source, the experiment file (no default in code): every key is required,
    a misspelt or unknown key, an unknown delta and impossible numbers are refused; no proxy check without one."""
    assert proxy.read_rule(RULE) == RULE and proxy.read_rule(None) is None and proxy.read_rule(False) is None
    for bad, msg in [(True, "write the rule out"), ({"k_top": 4}, "lacks"), ({**RULE, "k_tops": 4}, "unknown keys"),
                     ({**RULE, "delta": "d_infos"}, "delta must be one of"), ({**RULE, "k_top": 0}, "whole number"),
                     ({**RULE, "k_top_delta": 1.5}, "whole number"), ({**RULE, "min_correlation": 2}, r"\[-1, 1\]")]:
        with pytest.raises(ConfigError, match=msg):
            proxy.read_rule(bad)
    with pytest.raises(ConfigError, match="needs its rule"):
        proxy.proxy_outcome(pd.DataFrame(columns=list(PROXY_COLUMNS)), None)


def test_the_selectors_are_named_by_their_owners():
    """DUP-I3: S2 is the fast score's margin over all positions (authorship/metrics/margins.py), S3 the panel's
    first_is_any_true (the steer stage's first_name mode writes the panel's name)."""
    from elm.authorship.metrics.margins import MARGIN_KEYS
    from elm.authorship.metrics.panel import PANEL_METRICS
    assert proxy.S2_METRIC == "margin_all" and proxy.S2_METRIC in MARGIN_KEYS
    assert proxy.S3_METRIC == "first_is_any_true" and proxy.S3_METRIC in PANEL_METRICS
