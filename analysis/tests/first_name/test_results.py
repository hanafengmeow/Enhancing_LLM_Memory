"""results.py: a table is written with exactly its columns and a row with other keys is refused; a run's README names
every column of every table; an incomplete run or one lacking a file is not read."""

import pytest
from shared_core.common.runs import UpstreamError, write_run_card

from analysis.first_name import results


def test_a_table_has_exactly_its_columns(tmp_path):
    cols = {"a": "first", "b": "second"}
    results.write_table(tmp_path / "t.csv", [{"a": 1, "b": None}], cols)
    assert (tmp_path / "t.csv").read_text(encoding="utf-8") == "a,b\n1,\n"
    results.write_table(tmp_path / "e.csv", [], cols)
    assert (tmp_path / "e.csv").read_text(encoding="utf-8") == "a,b\n"
    with pytest.raises(ValueError):
        results.write_table(tmp_path / "bad.csv", [{"a": 1}], cols)
    with pytest.raises(ValueError):
        results.write_table(tmp_path / "bad.csv", [{"a": 1, "b": 2, "c": 3}], cols)


def test_the_readme_names_every_column():
    text = results.run_readme({"run_id": "r", "status": "complete", "written": {"first_name": 3},
                               "settings": {"sample_run": "sample/x", "first_name_rule": "fr", "chain_rule": "cr"}})
    for columns in (results.PAPER_COLUMNS, results.CHAIN_COLUMNS, results.SUMMARY_COLUMNS):
        assert all(f"| {k} |" in text for k in columns)
    assert "fr" in text and "cr" in text and all(f"`{f}`" in text for f in results.FILES)


def test_an_incomplete_run_or_a_missing_file_is_not_read(data_root):
    from shared_core.common.config import runs_dir
    d = runs_dir(results.STEP) / "2026-11-04_qwen3-32b_half"
    d.mkdir(parents=True)
    write_run_card(d, status="started", settings={})
    with pytest.raises(UpstreamError):
        results.load_table(f"{results.STEP}/{d.name}", results.PAPERS_FILE)
    write_run_card(d, status="complete")
    with pytest.raises(UpstreamError):                           # complete but without its files
        results.complete_run_dir(f"{results.STEP}/{d.name}")
    with pytest.raises(ValueError):
        results.load_table(f"{results.STEP}/{d.name}", "other.csv")
