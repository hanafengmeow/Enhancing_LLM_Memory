"""results.py: a table is written with exactly its documented columns, no value as an empty cell; the loader reads a
complete run only; the run's README and the analysis README name every column and every metric."""

import re
from pathlib import Path

import pytest
from shared_core.common.runs import UpstreamError, write_run_card

from analysis.score import results
from analysis.score.answers import METRICS

FOLDER = Path(__file__).resolve().parents[2]                 # analysis/


def _row(**change):
    return {**dict.fromkeys(results.BIN_COLUMNS, 1), "citation_bin": "0-2", **change}


def test_a_table_is_written_with_its_columns_and_no_value_is_empty(tmp_path):
    results.write_table(tmp_path, results.BINS_FILE, [_row(d_precision=None, d_m_low=float("nan")), _row(d_m=0.5)])
    lines = (tmp_path / results.BINS_FILE).read_text().splitlines()
    assert lines[0].split(",") == list(results.BIN_COLUMNS) and len(lines) == 3
    first = dict(zip(lines[0].split(","), lines[1].split(",")))
    assert first["d_precision"] == "" and first["d_m_low"] == "" and first["citation_bin"] == "0-2"
    with pytest.raises(ValueError, match="\\['surprise'\\]"):
        results.write_table(tmp_path, results.BINS_FILE, [_row(surprise=1)])
    with pytest.raises(ValueError, match="\\['papers'\\]"):
        results.write_table(tmp_path, results.BINS_FILE, [{k: v for k, v in _row().items() if k != "papers"}])
    with pytest.raises(ValueError, match="no rows"):
        results.write_table(tmp_path, results.PAPERS_FILE, [])
    assert not (tmp_path / results.PAPERS_FILE).exists()


def test_the_columns_are_the_decided_ones():
    """The user's list of 2026-12-14: ids, part, group, bin, block, orders, then baseline_<metric> and method_<metric>;
    per bin the baseline mean, the method mean, the difference and its interval for every metric, and the counts."""
    assert list(METRICS) == ["m", "h", "u", "names", "m_strict", "coverage", "recall", "precision", "f1", "perfect", "any",
                             "first_author", "no_names"]
    assert list(results.PAPER_COLUMNS)[:6] == ["paper_id", "part", "group", "citation_bin", "block_id", "orders"]
    for x in METRICS:
        assert {f"baseline_{x}", f"method_{x}"} <= set(results.PAPER_COLUMNS)
        assert {f"baseline_{x}", f"method_{x}", f"d_{x}", f"d_{x}_low", f"d_{x}_high"} <= set(results.BIN_COLUMNS)
    assert {"papers", "baseline_answers_no_names", "method_answers_no_names", "gained", "lost", "method_rule_agrees"} <= set(results.BIN_COLUMNS)
    assert "M / (M + U)" in METRICS["coverage"] and "M / (M + H + U)" in METRICS["recall"] and "M / (M + H)" in METRICS["precision"]
    assert "2M / (2M + H + U)" in METRICS["f1"] and len(results.BINS) == 13


def test_every_column_is_in_the_run_readme_and_the_analysis_readme():
    card = {"run_id": "r", "status": "complete", "written": {"papers": 3},
            "settings": {"source": {"kind": "starts_names", "shards": 3}, "partial": [1, 3], "rules": {"none": "NONE RULE"}}}
    text = results.run_readme(card)
    assert text.startswith("# r") and "NONE RULE" in text and "**A partial set: shards [1, 3] of 3 only.**" in text
    assert all(f"| `{k}` |" in text for columns in results.TABLES.values() for k in columns)
    assert "A partial set" not in results.run_readme({**card, "settings": {**card["settings"], "partial": None}})
    readme = (FOLDER / "src" / "analysis" / "score" / "README.md").read_text()
    metrics = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", readme, re.S | re.M).group(1)
    documented = set(re.findall(r"`([a-z_0-9<>]+)`", metrics))
    assert not set(METRICS) - documented, sorted(set(METRICS) - documented)
    plain = {c for columns in results.TABLES.values() for c in columns if not any(c.endswith(f"_{x}") or f"_{x}_" in c for x in METRICS)}
    assert not plain - documented, sorted(plain - documented)


def test_only_a_complete_run_with_its_tables_is_read(starts):
    d = starts.root / "analysis" / "data" / "runs" / "score" / "2026-12-14_qwen3-32b_t"
    d.mkdir(parents=True)
    with pytest.raises(UpstreamError, match="no complete score run"):
        results.load_table(d, results.BINS_FILE)
    results.write_table(d, results.BINS_FILE, [_row()])
    write_run_card(d, status="complete", settings={})
    with pytest.raises(UpstreamError, match="lacks \\['papers.csv'\\]"):
        results.load_table(d, results.BINS_FILE)
    (d / results.PAPERS_FILE).write_text("paper_id,part\n007,test\n")
    assert results.load_table(d, results.PAPERS_FILE)["paper_id"].tolist() == ["007"]       # an id stays text
    assert results.load_table(d, results.BINS_FILE)["citation_bin"].tolist() == ["0-2"]
    with pytest.raises(ValueError, match="not one of"):
        results.load_table(d, "summary.csv")


def test_the_transitions_table_is_written_apart_from_the_tables_every_run_has(tmp_path):
    """transitions.csv (design 7.4) is not one of TABLES, so a run without it is complete as before and its README
    names no such table; a card that holds transitions prints the table's columns and its counts."""
    assert results.TRANSITIONS_FILE == "transitions.csv" and results.TRANSITIONS_FILE not in results.TABLES
    assert list(results.TRANSITION_COLUMNS) == ["paper_id", "part", "citation_bin", "baseline_m", "method_m", "retained",
                                                "recovered", "lost", "n_retained", "n_recovered", "n_lost", "gold_repeated",
                                                "gold_same_initial"]
    row = {**dict.fromkeys(results.TRANSITION_COLUMNS, 0), "paper_id": "p1", "retained": [0], "recovered": [1, 2], "lost": []}
    results.write_table(tmp_path, results.TRANSITIONS_FILE, [row])
    lines = (tmp_path / results.TRANSITIONS_FILE).read_text().splitlines()
    assert lines[0].split(",") == list(results.TRANSITION_COLUMNS) and '"[1, 2]"' in lines[1]
    with pytest.raises(ValueError, match="\\['surprise'\\]"):
        results.write_table(tmp_path, results.TRANSITIONS_FILE, [{**row, "surprise": 1}])
    card = {"run_id": "r", "status": "complete", "settings": {"source": {"kind": "starts_lists"}}}
    assert "transitions" not in results.run_readme(card)
    counts = {"all": {"papers": 6, "retained": 3, "recovered": 3, "lost": 2}}
    text = results.run_readme({**card, "transitions": counts})
    assert "## `transitions.csv`" in text and all(f"| `{k}` |" in text for k in results.TRANSITION_COLUMNS)
    assert "'retained': 3" in text
