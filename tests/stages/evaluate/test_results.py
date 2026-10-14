"""What an evaluate run leaves (elm.stages.evaluate.results): the constants and the loaders."""

import pandas as pd

from elm.stages.evaluate import results


def test_constants():
    assert results.VARIANTS == ("all", "no_leak") and results.BASELINE_COMPARISON == "baseline" and results.GROUP_ALL == "all"
    assert results.METRIC_COLUMNS[-1] == "m_chance" and results.EFFECT_COLUMNS == tuple(f"d_{m}" for m in results.METRIC_COLUMNS)
    assert set(results.WRITTEN_COLUMNS) == {"tests.csv", "groups.csv", "bins.csv", "papers.csv"}
    assert "leaks" in results.PAPER_COLUMNS and "rank" in results.TEST_COLUMNS and "bin" in results.BIN_COLUMNS


def test_loaders(tmp_dir):
    for name, cols in results.WRITTEN_COLUMNS.items():
        pd.DataFrame([{c: ("p01" if c == "paper_id" else 1) for c in cols}]).to_csv(tmp_dir / name, index=False)
    assert tuple(results.load_tests(tmp_dir).columns) == results.TEST_COLUMNS
    assert tuple(results.load_groups(tmp_dir).columns) == results.GROUP_COLUMNS
    assert tuple(results.load_bins(tmp_dir).columns) == results.BIN_COLUMNS
    assert results.load_papers(tmp_dir)["paper_id"].tolist() == ["p01"]
