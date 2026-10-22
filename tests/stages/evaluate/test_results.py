"""What an evaluate run leaves (elm.stages.evaluate.results): the constants (the pre-registration file is read by
common/prereg.py, tests/common/test_prereg.py)."""

from elm.stages.evaluate import results


def test_constants():
    assert results.VARIANTS == ("all", "no_leak") and results.BASELINE_COMPARISON == "baseline" and results.GROUP_ALL == "all"
    assert results.METRIC_COLUMNS[-1] == "m_chance" and results.EFFECT_COLUMNS == tuple(f"d_{m}" for m in results.METRIC_COLUMNS)
    assert set(results.WRITTEN_COLUMNS) == {"tests.csv", "groups.csv", "bins.csv", "papers.csv", "known_minus_unknown.csv", "proxy.csv",
                                            "proxy_rule.json", "bin_intervals.csv", "rescues.csv"}
    assert results.RESCUE_LEVEL_COLUMNS == ("rescued_L1", "rescued_L2", "rescued_L3", "rescued_L4") and results.CONTROLS_SUFFIX == ":controls"
    assert results.bins_figure_name("m", "known", "real-x-plus") == "bins_m_known_real-x-plus.png" and results.FIGURES_DIR == "figures"
    assert "leaks" in results.PAPER_TABLE_COLUMNS and "rank" in results.TEST_COLUMNS and "bin" in results.BIN_COLUMNS
    assert results.PROXY_COLUMNS[-5:] == results.PROXY_DELTAS and "s2_effect" in results.PROXY_COLUMNS and "selector" in results.PROXY_RULE_KEYS
    assert {"n_real", "spread", "reason"} <= set(results.PROXY_RULE_KEYS) and results.TEST_COLUMNS[2] == "cell"
    assert not hasattr(results, "load_prereg")                                  # one owner: common/prereg.py
