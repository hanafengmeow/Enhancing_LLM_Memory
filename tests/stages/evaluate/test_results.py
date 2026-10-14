"""What an evaluate run leaves (elm.stages.evaluate.results): the constants and the loaders."""

import json

import pandas as pd

from elm.stages.evaluate import results


def test_constants():
    assert results.VARIANTS == ("all", "no_leak") and results.BASELINE_COMPARISON == "baseline" and results.GROUP_ALL == "all"
    assert results.METRIC_COLUMNS[-1] == "m_chance" and results.EFFECT_COLUMNS == tuple(f"d_{m}" for m in results.METRIC_COLUMNS)
    assert set(results.WRITTEN_COLUMNS) == {"tests.csv", "groups.csv", "bins.csv", "papers.csv", "proxy.csv", "proxy_rule.json"}
    assert "leaks" in results.PAPER_COLUMNS and "rank" in results.TEST_COLUMNS and "bin" in results.BIN_COLUMNS
    assert results.PROXY_COLUMNS[-5:] == results.PROXY_DELTAS and "s2_effect" in results.PROXY_COLUMNS and "selector" in results.PROXY_RULE_KEYS
    assert {"n_real", "spread", "reason"} <= set(results.PROXY_RULE_KEYS) and results.TEST_COLUMNS[2] == "cell"


def test_loaders(tmp_dir):
    for name, cols in results.WRITTEN_COLUMNS.items():
        if name.endswith(".csv"):
            pd.DataFrame([{c: ("p01" if c == "paper_id" else 1) for c in cols}]).to_csv(tmp_dir / name, index=False)
    (tmp_dir / results.PROXY_RULE_FILE).write_text(json.dumps({k: 1 for k in results.PROXY_RULE_KEYS}), encoding="utf-8")
    assert tuple(results.load_tests(tmp_dir).columns) == results.TEST_COLUMNS
    assert tuple(results.load_groups(tmp_dir).columns) == results.GROUP_COLUMNS
    assert tuple(results.load_bins(tmp_dir).columns) == results.BIN_COLUMNS
    assert results.load_papers(tmp_dir)["paper_id"].tolist() == ["p01"]
    assert tuple(results.load_proxy(tmp_dir).columns) == results.PROXY_COLUMNS
    assert tuple(results.load_proxy_rule(tmp_dir)) == results.PROXY_RULE_KEYS
