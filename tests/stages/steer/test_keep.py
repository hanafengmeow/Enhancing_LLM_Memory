"""The keep rules of a steer run (elm.stages.steer.keep) on hand-written selection tables: top and spread,
the bar enforced (require_above_bar), the keep metric falling back when the mode lacks it, and the reason
recorded when nothing is kept."""

import pytest

from elm.stages.steer import keep, report
from elm.stages.steer.results import SCORE
from .test_report import EFFECTS16, GRID, GRID16, REAL10, V, W, _rows


def test_the_bar_and_the_metric_fallback():
    t = report.effects_table(_rows(), GRID, ["margin_all", "margin_pos1"])
    both = keep.keep_settings(t, {}, SCORE)
    assert [s["setting_id"] for s in both["settings"]] == [V.setting_id, W.setting_id] and both["rule"]["require_above_bar"] is False
    assert both["bar"] == pytest.approx(0.5) and both["n_kept"] == 2 and both["reason"] is None and both["note"] is None
    assert [s["above_bar"] for s in both["settings"]] == [True, False]
    # the bar enforced (screen B): only settings above the largest control effect of any cell may be kept
    above = keep.keep_settings(t, {"require_above_bar": True}, SCORE)
    assert [s["setting_id"] for s in above["settings"]] == [V.setting_id] and above["n_kept"] == 1 and above["reason"] is None
    none = keep.keep_settings(t, {"require_above_bar": True, "metric": "margin_pos1"}, SCORE)   # every real effect negative
    assert none["settings"] == [] and none["n_kept"] == 0 and "above the bar" in none["reason"] and "best real effect" in none["reason"]
    only_all = report.effects_table(_rows(), GRID, ["margin_all"])
    assert "no row of metric" in keep.keep_settings(only_all, {"metric": "margin_pos1"}, SCORE)["reason"]   # the metric was not measured
    assert keep.keep_settings(only_all.iloc[:0], {}, SCORE)["reason"] == keep.NO_TARGETS
    # a keep metric the mode does not measure falls back to the mode's first metric, and says so
    fb = keep.keep_settings(t.assign(metric=t["metric"].replace({"margin_all": "any_true_first"})), {"metric": "margin_all"}, "first_name")
    assert fb["metric"] == "any_true_first" and "does not exist in mode 'first_name'" in fb["note"] and fb["n_kept"] == 2


# ── the spread rule on the toy ranking of test_report.py (REAL10, CTRL6, GRID16, EFFECTS16) ──

def test_spread_rule_keeps_top_middle_bottom_and_spaced_controls():
    t = report.effects_table(_rows(effects=EFFECTS16), GRID16, ["margin_all"])
    kept = keep.keep_settings(t, {"rule": "spread", "metric": "margin_all", "k_top": 2, "k_middle": 2, "k_bottom": 2, "k_controls": 3}, SCORE)
    s = kept["settings"]
    assert kept["rule"]["rule"] == "spread" and len(s) == 9
    assert [x["band"] for x in s] == ["top", "top", "middle", "middle", "bottom", "bottom", "control", "control", "control"]
    real_ids = [r.setting_id for r in REAL10]
    assert [x["setting_id"] for x in s[:6]] == [real_ids[i] for i in (0, 1, 3, 4, 8, 9)]           # best two, around the median, worst two
    assert [x["effect"] for x in s[:6]] == pytest.approx([1.0, 0.9, 0.7, 0.6, 0.2, 0.1])
    assert [x["effect"] for x in s[6:]] == pytest.approx([0.95, 0.35, -0.5])                      # the controls' ranking: first, middle, last
    assert [x["rank"] for x in s] == [1, 3, 5, 6, 12, 14, 2, 10, 16]                             # by effect among all 16 settings
    assert all(x["kind"] == "random" for x in s[6:]) and all(x["kind"] == "real" for x in s[:6])
    assert all(k in s[0] for k in ("layer", "alpha", "position", "z_cell", "z_pooled"))
    # the defaults (4/4/4/4) and an overlap: a setting counts once, in the first band it falls in
    d = keep.keep_settings(t, {"rule": "spread"}, SCORE)["settings"]
    assert len(d) == 10 + 4 and [x["band"] for x in d].count("middle") == 2                       # top 4 = ranks 1-4; middle 3-6 -> 5, 6
    big = keep.keep_settings(t, {"rule": "spread", "k_top": 20, "k_middle": 20, "k_bottom": 20, "k_controls": 20}, SCORE)["settings"]
    assert len(big) == 16 and len({x["setting_id"] for x in big}) == 16
    # the bar enforced: the top band holds only settings above every control (0.95 here: the best real setting only);
    # the middle and bottom bands still span every real setting, so the proxy check keeps its range
    barred = keep.keep_settings(t, {"rule": "spread", "require_above_bar": True, "k_top": 2, "k_middle": 2, "k_bottom": 2, "k_controls": 2}, SCORE)
    assert [x["band"] for x in barred["settings"]] == ["top", "middle", "middle", "bottom", "bottom", "control", "control"]
    assert barred["settings"][0]["setting_id"] == REAL10[0].setting_id and barred["settings"][0]["above_bar"] is True
    assert barred["bar"] == pytest.approx(0.95) and barred["n_kept"] == 7 and barred["reason"] is None


def test_spread_notes_an_empty_band():
    """kept_settings.json says (``note``) when a band of ``spread`` came out empty: no control ran, or every
    setting of the band was already taken by an earlier band; a band of size 0 is not asked for and gets no
    note; the metric fallback and an empty band both go into the note."""
    t = report.effects_table(_rows(effects=EFFECTS16), GRID16, ["margin_all"])
    no_controls = t[~t["kind"].isin(["random", "shuffled"])]
    kept = keep.keep_settings(no_controls, {"rule": "spread", "k_controls": 2}, SCORE)
    assert kept["n_kept"] == 10 and kept["note"] == "spread: the control band is empty (no control ran)"
    assert keep.keep_settings(no_controls, {"rule": "spread", "k_controls": 0}, SCORE)["note"] is None
    big = keep.keep_settings(t, {"rule": "spread", "k_top": 20, "k_middle": 2, "k_bottom": 2, "k_controls": 2}, SCORE)
    assert big["note"] == ("spread: the middle band is empty (every setting already in an earlier band); "
                           "spread: the bottom band is empty (every setting already in an earlier band)")
    assert big["n_kept"] == 12 and keep.keep_settings(t, {"rule": "spread"}, SCORE)["note"] is None
    fb = keep.keep_settings(no_controls.assign(metric="any_true_first"), {"rule": "spread", "metric": "margin_all"}, "first_name")
    assert fb["note"].startswith("keep metric 'margin_all' does not exist") and "the control band is empty" in fb["note"]
