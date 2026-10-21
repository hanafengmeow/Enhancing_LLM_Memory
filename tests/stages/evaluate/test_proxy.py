"""The proxy check (elm.stages.evaluate.proxy) on toy tables: the per-setting table from the kept settings,
the S2 effects, their z within the cell and the generation deltas; a perfect proxy gives a correlation of 1 and
passes the top condition, a reversed one gives -1 and fails; the rule is read on the z ranking (the screens')
and the raw effect's numbers are reported next to it; the selector the rule names; the checks."""

import json
import math

import pandas as pd
import pytest

from elm.common.config import ConfigError
from elm.common.runs import UpstreamError
from elm.stages.evaluate import proxy
from elm.stages.evaluate.results import PROXY_COLUMNS, PROXY_DELTAS, PROXY_RULE_KEYS

RULE = {"k_top": 4, "k_top_delta": 2, "min_correlation": 0.5, "delta": "d_info"}     # the rule fixed on 2026-10-14 (plan v3's proxy check; its config was removed on 2026-10-21)

SETTINGS = [f"s{i}" for i in range(8)]                    # s0 the best by S2 ... s7 the worst (by effect and by z)
BANDS = ["top", "top", "middle", "middle", "bottom", "bottom", "control", "control"]


def _kept(effects, z):
    return {"metric": "margin_all",
            "settings": [{"setting_id": s, "kind": "real" if i < 6 else "random", "band": BANDS[i], "rank": i + 1,
                          "effect": effects[s], "z_cell": z[s]} for i, s in enumerate(SETTINGS) if s in effects]
            + [{"setting_id": "baseline", "kind": "baseline"}]}


EFFECTS = {s: 1.0 - 0.1 * i for i, s in enumerate(SETTINGS)}
KEPT = _kept(EFFECTS, {s: 5 * e for s, e in EFFECTS.items()})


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
    t = proxy.proxy_table("steer/ans", "steer/scr", _papers({s: 0.5 - 0.05 * i for i, s in enumerate(SETTINGS)}), KEPT, _s2(EFFECTS))
    assert tuple(t.columns) == PROXY_COLUMNS and t["setting_id"].tolist() == SETTINGS                    # the baseline left out
    assert t["run"].unique().tolist() == ["steer/ans"] and t["score_run"].unique().tolist() == ["steer/scr"]
    assert t["rank"].tolist() == list(range(1, 9)) and t["band"].tolist()[:2] == ["top", "top"] and t["kind"].tolist()[-1] == "random"
    assert t["s2_effect"].tolist() == pytest.approx([EFFECTS[s] for s in SETTINGS]) and (t["n_papers"] == 3).all()
    assert t["s2_z_cell"].tolist() == pytest.approx([5 * EFFECTS[s] for s in SETTINGS])                    # the kept z_cell
    assert t["d_info"].tolist() == pytest.approx([0.5 - 0.05 * i for i in range(8)]) and t["d_h"].iloc[0] == pytest.approx(1.0)
    # a kept setting the answers run does not hold is left out; a missing S2 effect or z is NaN
    no_z = {**KEPT, "settings": [{**s, "z_cell": None} if s["setting_id"] == "s3" else s for s in KEPT["settings"]]}
    short = proxy.proxy_table("r", "q", _papers({"s0": 0.1, "s3": 0.2}), no_z, _s2({"s0": 0.9}))
    assert short["setting_id"].tolist() == ["s0", "s3"] and math.isnan(short["s2_effect"].iloc[1]) and math.isnan(short["s2_z_cell"].iloc[1])
    assert proxy.proxy_table("r", "q", _papers({}), KEPT, _s2({})).empty


def test_a_perfect_proxy_and_a_reversed_one():
    good = proxy.proxy_table("r", "q", _papers({s: 0.5 - 0.05 * i for i, s in enumerate(SETTINGS)}), KEPT, _s2(EFFECTS))
    out = proxy.proxy_outcome(good, RULE)
    assert tuple(out) == PROXY_RULE_KEYS and out["n_settings"] == 8 and out["rule"]["delta"] == "d_info"
    for ranking in ("z", "effect"):
        assert all(out[f"spearman_{ranking}"][d] == pytest.approx(1.0) for d in PROXY_DELTAS)
        assert out[f"top_by_s2_{ranking}"] == ["s0", "s1", "s2", "s3"] and out[f"top_condition_{ranking}"] and out[f"correlation_ok_{ranking}"]
    assert out["top_by_delta"] == ["s0", "s1"] and out["s2_is_selector"] and out["selector"] == {"mode": "score", "metric": "margin_all"}
    assert out["line"] == "top-4 by S2 (z within the cell) contains the top-2 by delta Info: yes; by the raw S2 effect: yes"
    bad = proxy.proxy_table("r", "q", _papers({s: 0.1 + 0.05 * i for i, s in enumerate(SETTINGS)}), KEPT, _s2(EFFECTS))
    out = proxy.proxy_outcome(bad, RULE)
    assert all(out["spearman_z"][d] == pytest.approx(-1.0) for d in PROXY_DELTAS) and out["top_by_delta"] == ["s5", "s4"]   # real only
    assert not out["top_condition_z"] and not out["correlation_ok_z"] and not out["s2_is_selector"]
    assert out["selector"] == {"mode": "first_name", "metric": "first_is_any_true"} and out["line"].endswith("by the raw S2 effect: no")
    # the two halves of the rule are separate: a top-4 that holds the top-2 but a weak correlation elsewhere
    mixed = proxy.proxy_table("r", "q", _papers({s: v for s, v in zip(SETTINGS, [0.9, 0.8, 0.1, 0.2, 0.7, 0.6, 0.5, 0.4])}), KEPT, _s2(EFFECTS))
    out = proxy.proxy_outcome(mixed, {**RULE, "min_correlation": 0.9})
    assert out["top_condition_z"] and out["top_by_delta"] == ["s0", "s1"] and not out["correlation_ok_z"] and not out["s2_is_selector"]
    assert 0.2 < out["spearman_z"]["d_info"] < 0.9 and out["reason"] == "rule" and out["n_real"] == 6
    empty = proxy.proxy_outcome(mixed.iloc[:0], RULE)
    assert empty["n_settings"] == 0 and not empty["s2_is_selector"] and all(v is None for v in empty["spearman_z"].values())
    assert empty["spread"] == 0.0 and empty["reason"] == "no spread" and empty["selector"]["mode"] == "first_name"


def test_the_rule_is_read_on_the_z_ranking_and_the_effect_is_reported_next_to_it():
    """Plan v3 section 7 (audit STE-F2, user 2026-10-14). Worked example: setting a sits in a cell whose random
    controls spread widely (layer 8: effect 1.0, but only z 1.0 within its cell), b and c in tight cells (effects
    0.6 and 0.5, z 6 and 5); generation gains most under b and c. Ranked by z, as the screens rank, the top-2
    are b and c and Spearman with delta Info is 0.66: S2 is the selector. Ranked by the raw effect the top-2
    are a and b and Spearman is 0.14: reported, it decides nothing. The reverse case (generation follows the
    raw effect) gives first_name, whatever the raw effect says."""
    names = ["a", "b", "c", "d", "e", "f"]
    effect = dict(zip(names, [1.0, 0.6, 0.5, 0.4, 0.2, 0.1]))
    z = dict(zip(names, [1.0, 6.0, 5.0, 0.5, 0.2, 0.1]))
    kept = {"metric": "margin_all", "settings": [{"setting_id": s, "kind": "real", "band": "top", "rank": i + 1, "effect": effect[s],
                                                  "z_cell": z[s]} for i, s in enumerate(names)]}
    rule = {**RULE, "k_top": 2, "k_top_delta": 2}
    follows_z = proxy.proxy_table("r", "q", _papers(dict(zip(names, [0.02, 0.30, 0.25, 0.05, 0.04, 0.03]))), kept, _s2(effect))
    out = proxy.proxy_outcome(follows_z, rule)
    assert out["top_by_delta"] == ["b", "c"] and out["top_by_s2_z"] == ["b", "c"] and out["top_by_s2_effect"] == ["a", "b"]
    assert out["spearman_z"]["d_info"] == pytest.approx(1 - 6 * 12 / (6 * 35)) and out["spearman_effect"]["d_info"] == pytest.approx(1 - 6 * 30 / (6 * 35))
    assert out["top_condition_z"] and out["correlation_ok_z"] and not out["top_condition_effect"] and not out["correlation_ok_effect"]
    assert out["s2_is_selector"] and out["selector"]["mode"] == "score"
    assert out["line"] == "top-2 by S2 (z within the cell) contains the top-2 by delta Info: yes; by the raw S2 effect: no"
    follows_effect = proxy.proxy_table("r", "q", _papers(dict(zip(names, [0.30, 0.25, 0.20, 0.05, 0.04, 0.03]))), kept, _s2(effect))
    out = proxy.proxy_outcome(follows_effect, rule)
    assert out["top_condition_effect"] and out["correlation_ok_effect"] and not out["top_condition_z"]
    assert not out["s2_is_selector"] and out["selector"] == {"mode": "first_name", "metric": "first_is_any_true"}
    # ties in z are broken by the effect, as the screens break them; a NaN z ranks last
    tied = {**kept, "settings": [{**s, "z_cell": {"a": 6.0, "c": None}.get(s["setting_id"], s["z_cell"])} for s in kept["settings"]]}
    out = proxy.proxy_outcome(proxy.proxy_table("r", "q", _papers(dict(zip(names, [0.3, 0.2, 0.1, 0.0, 0.0, 0.0]))), tied, _s2(effect)),
                              {**RULE, "k_top": 6, "k_top_delta": 1})
    assert out["top_by_s2_z"] == ["a", "b", "d", "e", "f", "c"]


def test_the_top_condition_counts_real_settings_only():
    """A control that leads on S2 and on delta Info does not fill the top sets: the question is which real
    vectors the screen would pick."""
    effects = {**EFFECTS, "s6": 2.0}                                         # a random control leads on S2 ...
    deltas = {s: 0.5 - 0.05 * i for i, s in enumerate(SETTINGS)}
    deltas["s6"] = 0.9                                                       # ... and on delta Info
    kept = _kept(effects, {s: 5 * e for s, e in effects.items()})
    out = proxy.proxy_outcome(proxy.proxy_table("r", "q", _papers(deltas), kept, _s2(effects)), {**RULE, "k_top": 2, "k_top_delta": 1})
    assert out["top_by_s2_z"] == ["s0", "s1"] and out["top_by_delta"] == ["s0"] and out["top_condition_z"] and out["n_real"] == 6
    assert out["n_settings"] == 8 and json.loads(json.dumps(out, allow_nan=False))["spearman_z"]["d_info"] == pytest.approx(out["spearman_z"]["d_info"])


def test_no_spread_of_the_deltas_gives_first_name_with_the_reason():
    """Every setting leaves generation unchanged (the toy model, or strengths too small): the rule cannot be
    read, the selector is first_name, the reason says no spread, and the JSON holds null, never NaN."""
    flat = proxy.proxy_table("r", "q", _papers({s: 0.0 for s in SETTINGS}, papers=("a",)), KEPT, _s2(EFFECTS))
    out = proxy.proxy_outcome(flat, RULE)
    assert out["spread"] == 0.0 and out["reason"] == "no spread" and out["selector"] == {"mode": "first_name", "metric": "first_is_any_true"}
    assert not out["s2_is_selector"] and not out["top_condition_z"] and not out["correlation_ok_z"] and not out["top_condition_effect"]
    assert all(v is None for v in out["spearman_z"].values()) and "no setting changed generation" in out["line"]
    text = json.dumps(out, allow_nan=False)                                   # strict JSON: null, no NaN
    assert "NaN" not in text and json.loads(text)["spearman_effect"]["d_info"] is None
    tiny = proxy.proxy_table("r", "q", _papers({s: 1e-9 * i for i, s in enumerate(SETTINGS)}, papers=("a",)), KEPT, _s2(EFFECTS))
    assert proxy.proxy_outcome(tiny, RULE)["reason"] == "no spread"             # near-zero spread counts as none


def test_the_two_runs_must_hold_the_same_papers_and_the_score_run_must_keep_by_s2():
    """z comes from the score run's kept settings (its known papers), the deltas from the answers run's known papers: an S2
    effect recomputed on the answers run's papers that differs from the kept one means other papers, refused;
    so is a score run that kept its settings by another metric (its z_cell is not S2's)."""
    t = proxy.proxy_table("r", "q", _papers({s: 0.1 for s in SETTINGS}), KEPT, _s2({s: e + 1e-12 for s, e in EFFECTS.items()}))
    proxy.check_same_papers(t, KEPT)                                             # the same number up to rounding
    other = proxy.proxy_table("r", "q", _papers({s: 0.1 for s in SETTINGS}), KEPT, _s2({**EFFECTS, "s2": 0.55}))
    with pytest.raises(UpstreamError, match="not the score run's"):
        proxy.check_same_papers(other, KEPT)
    with pytest.raises(UpstreamError, match="kept them by 'margin_pos1'"):
        proxy.check_same_papers(t, {**KEPT, "metric": "margin_pos1"})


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
