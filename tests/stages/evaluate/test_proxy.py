"""The proxy check (elm.stages.evaluate.proxy) on toy tables: the per-setting table from the kept settings,
the S2 effects and the generation deltas; a perfect proxy gives a correlation of 1 and passes the top
condition, a reversed one gives -1 and fails; the selector the rule names."""

import math

import pandas as pd
import pytest

from elm.stages.evaluate import proxy
from elm.stages.evaluate.results import PROXY_COLUMNS, PROXY_DELTAS, PROXY_RULE_KEYS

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
    out = proxy.proxy_outcome(good, {"k_top": 4, "k_top_delta": 2, "min_correlation": 0.5})
    assert tuple(out) == PROXY_RULE_KEYS and out["n_settings"] == 8 and out["rule"]["delta"] == "d_info"
    assert all(out["spearman"][d] == pytest.approx(1.0) for d in PROXY_DELTAS)
    assert out["top_by_s2"] == ["s0", "s1", "s2", "s3"] and out["top_by_delta"] == ["s0", "s1"]
    assert out["top_condition"] and out["correlation_ok"] and out["s2_is_selector"]
    assert out["selector"] == {"mode": "score", "metric": "margin_all"}
    assert out["line"] == "top-4 by S2 contains the top-2 by delta Info: yes"
    bad = proxy.proxy_table("r", "q", _papers({s: 0.1 + 0.05 * i for i, s in enumerate(SETTINGS)}), KEPT, _s2(effects))
    out = proxy.proxy_outcome(bad, None)
    assert all(out["spearman"][d] == pytest.approx(-1.0) for d in PROXY_DELTAS) and out["top_by_delta"] == ["s7", "s6"]
    assert not out["top_condition"] and not out["correlation_ok"] and not out["s2_is_selector"]
    assert out["selector"] == {"mode": "first_name", "metric": "any_true_first"} and out["line"].endswith(": no")
    # the two halves of the rule are separate: a top-4 that holds the top-2 but a weak correlation elsewhere
    mixed = proxy.proxy_table("r", "q", _papers({s: v for s, v in zip(SETTINGS, [0.9, 0.8, 0.1, 0.2, 0.7, 0.6, 0.5, 0.4])}), KEPT, _s2(effects))
    out = proxy.proxy_outcome(mixed, {"min_correlation": 0.9})
    assert out["top_condition"] and out["top_by_delta"] == ["s0", "s1"] and not out["correlation_ok"] and not out["s2_is_selector"]
    assert 0.2 < out["spearman"]["d_info"] < 0.9
    empty = proxy.proxy_outcome(mixed.iloc[:0], None)
    assert empty["n_settings"] == 0 and not empty["s2_is_selector"] and all(math.isnan(v) for v in empty["spearman"].values())
