"""The keep rules of a steer run (elm.stages.steer.keep) on hand-written selection tables: one source of the
defaults (base.yaml steer.keep, every key checked), top and spread, the bar enforced (require_above_bar), the keep
metric refused when the mode does not measure it, and the reason recorded when nothing is kept."""

import pytest

from elm.common.config import ConfigError, load_config
from elm.stages.steer import keep
from elm.stages.steer.results import ANSWERS, FIRST_NAME, SCORE

from .conftest import EFFECTS16, GRID, GRID16, REAL10, V, W, selection_table, toy_rows


def test_the_rule_is_base_yaml_with_the_experiment_on_top():
    """Audit CFG-I1: base.yaml steer.keep holds every key; the experiment's keep overrides some of them; a misspelt
    key or an unknown rule is refused; nothing in code repeats a default."""
    base = load_config()["steer"]["keep"]
    assert set(base) == set(keep.KEEP_KEYS) and keep.keep_rule(None) == base and not hasattr(keep, "DEFAULT_KEEP")
    assert keep.keep_rule({"top_settings": 3}) == {**base, "top_settings": 3}
    with pytest.raises(ConfigError, match=r"unknown keys \['top_cell'\]"):
        keep.keep_rule({"top_cell": 8})
    with pytest.raises(ConfigError, match="keep.rule"):
        keep.keep_rule({"rule": "best"})
    assert keep.check_keep(keep.keep_rule({"metric": "first_is_any_true"}), FIRST_NAME) == "first_is_any_true"
    for metric, mode in (("margin_al", SCORE), ("margin_all", FIRST_NAME), ("any_true_first", FIRST_NAME), ("info", SCORE)):
        with pytest.raises(ConfigError, match="not measured"):                                  # audit STE-F13: refused, no fallback
            keep.check_keep(keep.keep_rule({"metric": metric}), mode)
    for metric in ("hr2", "h", "u", "n_names"):                     # Gemini audit AC-1: the rules keep the largest effects
        with pytest.raises(ConfigError, match="larger-is-better"):
            keep.check_keep(keep.keep_rule({"metric": metric}), ANSWERS)
    assert keep.check_keep(keep.keep_rule({"metric": "m"}), ANSWERS) == "m"


def test_keep_rule_top():
    t = selection_table(toy_rows(), GRID, ["margin_all"])
    kept = keep.keep_settings(t, {"metric": "margin_all", "beats_all_controls": True, "top_cells": 8}, SCORE)
    assert [s["setting_id"] for s in kept["settings"]] == [V.setting_id] and kept["metric"] == "margin_all" and kept["rule"]["rule"] == "top"
    assert kept["settings"][0]["layer"] == 4 and kept["settings"][0]["effect"] == pytest.approx(1.0)
    assert kept["settings"][0]["rank"] == 1 and kept["settings"][0]["band"] is None and kept["settings"][0]["bar"] == pytest.approx(0.5)
    loose = keep.keep_settings(t, {"top_settings": 1}, SCORE)                                     # beats_all_controls is off by default
    assert [s["setting_id"] for s in loose["settings"]] == [V.setting_id] and loose["rule"]["top_settings"] == 1
    assert loose["rule"]["beats_all_controls"] is False and loose["rule"]["top_cells"] == 16
    one_cell = keep.keep_settings(t, {"top_cells": 1}, SCORE)
    assert [s["setting_id"] for s in one_cell["settings"]] == [V.setting_id]                        # the cell with the best z_cell
    both = keep.keep_settings(t, {}, SCORE)
    assert [s["setting_id"] for s in both["settings"]] == [V.setting_id, W.setting_id]            # sorted by z_cell; -v never kept
    assert [s["rank"] for s in both["settings"]] == [1, 4]                                         # by effect among eligible + controls: 1.0, 0.5, 0.3, then W's 0.2 before the control's 0.2 (grid order)
    assert [s["setting_id"] for s in keep.keep_settings(t, {"top_settings": 10}, SCORE)["settings"]] == [V.setting_id, W.setting_id]
    assert both["bar"] == {"c1": pytest.approx(0.5), "c2": pytest.approx(0.5)} and both["n_kept"] == 2 and both["reason"] is None
    assert [s["above_bar"] for s in both["settings"]] == [True, False] and both["rule"]["require_above_bar"] is False and both["note"] is None


def test_the_bar_and_a_metric_that_was_not_measured():
    t = selection_table(toy_rows(), GRID, ["margin_all", "margin_pos1"])
    # the bar enforced (screen B): only settings above the largest effect any of their own controls reached in any cell
    above = keep.keep_settings(t, {"require_above_bar": True}, SCORE)
    assert [s["setting_id"] for s in above["settings"]] == [V.setting_id] and above["n_kept"] == 1 and above["reason"] is None
    none = keep.keep_settings(t, {"require_above_bar": True, "metric": "margin_pos1"}, SCORE)   # every real effect negative
    assert none["settings"] == [] and none["n_kept"] == 0 and "above the bar" in none["reason"] and "best real effect" in none["reason"]
    only_all = selection_table(toy_rows(), GRID, ["margin_all"])
    assert "no row of metric" in keep.keep_settings(only_all, {"metric": "margin_pos1"}, SCORE)["reason"]   # the metric was not measured
    assert keep.keep_settings(only_all.iloc[:0], {}, SCORE)["reason"] == keep.NO_KNOWN and keep.keep_settings(only_all.iloc[:0], {}, SCORE)["bar"] == {}


def test_spread_rule_keeps_top_middle_bottom_and_spaced_controls():
    t = selection_table(toy_rows(effects=EFFECTS16), GRID16, ["margin_all"])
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
    assert all(k in s[0] for k in ("layer", "alpha", "position", "z_cell", "z_pooled", "bar"))
    # the defaults (4/4/4/4 from base.yaml) and an overlap: a setting counts once, in the first band it falls in
    d = keep.keep_settings(t, {"rule": "spread"}, SCORE)["settings"]
    assert len(d) == 10 + 4 and [x["band"] for x in d].count("middle") == 2                       # top 4 = ranks 1-4; middle 3-6 -> 5, 6
    big = keep.keep_settings(t, {"rule": "spread", "k_top": 20, "k_middle": 20, "k_bottom": 20, "k_controls": 20}, SCORE)["settings"]
    assert len(big) == 16 and len({x["setting_id"] for x in big}) == 16
    # the bar enforced: the top band holds only settings above every control (0.95 here: the best real setting only);
    # the middle and bottom bands still span every real setting, so the proxy check keeps its range
    barred = keep.keep_settings(t, {"rule": "spread", "require_above_bar": True, "k_top": 2, "k_middle": 2, "k_bottom": 2, "k_controls": 2}, SCORE)
    assert [x["band"] for x in barred["settings"]] == ["top", "middle", "middle", "bottom", "bottom", "control", "control"]
    assert barred["settings"][0]["setting_id"] == REAL10[0].setting_id and barred["settings"][0]["above_bar"] is True
    assert barred["bar"] == {"c1": pytest.approx(0.95)} and barred["n_kept"] == 7 and barred["reason"] is None


def test_spread_notes_an_empty_band():
    """kept_settings.json says (``note``) when a band of ``spread`` came out empty: no control ran, or every
    setting of the band was already taken by an earlier band; a band of size 0 is not asked for and gets no
    note."""
    t = selection_table(toy_rows(effects=EFFECTS16), GRID16, ["margin_all"])
    no_controls = t[~t["kind"].isin(["random", "shuffled"])]
    kept = keep.keep_settings(no_controls, {"rule": "spread", "k_controls": 2}, SCORE)
    assert kept["n_kept"] == 10 and kept["note"] == "spread: the control band is empty (no control ran)"
    assert keep.keep_settings(no_controls, {"rule": "spread", "k_controls": 0}, SCORE)["note"] is None
    big = keep.keep_settings(t, {"rule": "spread", "k_top": 20, "k_middle": 2, "k_bottom": 2, "k_controls": 2}, SCORE)
    assert big["note"] == ("spread: the middle band is empty (every setting already in an earlier band); "
                           "spread: the bottom band is empty (every setting already in an earlier band)")
    assert big["n_kept"] == 12 and keep.keep_settings(t, {"rule": "spread"}, SCORE)["note"] is None
