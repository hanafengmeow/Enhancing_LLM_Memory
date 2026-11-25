"""The evaluate step's tables as files: the writer's refusals, missing values, the loaders and the documentation of
every column."""

import math
import re
from pathlib import Path

import pytest

from shared_core.common.runs import UpstreamError

from starts_choice.evaluate import results
from starts_choice.evaluate.results import DONOR_COLUMNS, DONOR_FILE, TABLES, load_table, write_table

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/


def _row(**change):
    return {**{k: 1 for k in DONOR_COLUMNS}, "group": "known", "band": "all", "arm": "starts", **change}


def test_a_table_is_written_with_its_documented_columns_in_order(tmp_path):
    write_table(tmp_path, DONOR_FILE, [_row(donor_true=math.nan, donor_any=None), _row(donor_true=0.5)])
    lines = (tmp_path / DONOR_FILE).read_text().splitlines()
    assert lines[0].split(",") == list(DONOR_COLUMNS)
    first = dict(zip(lines[0].split(","), lines[1].split(",")))
    assert first["donor_true"] == "" and first["donor_any"] == "" and first["arm"] == "starts"      # missing: empty, never nan
    assert dict(zip(lines[0].split(","), lines[2].split(",")))["donor_true"] == "0.5"


def test_a_row_with_other_columns_and_an_empty_table_are_refused(tmp_path):
    with pytest.raises(ValueError, match="\\['surprise'\\]"):
        write_table(tmp_path, DONOR_FILE, [_row(surprise=1)])
    with pytest.raises(ValueError, match="\\['donors'\\]"):
        write_table(tmp_path, DONOR_FILE, [{k: v for k, v in _row().items() if k != "donors"}])
    with pytest.raises(ValueError, match="no rows"):
        write_table(tmp_path, DONOR_FILE, [])
    assert not (tmp_path / DONOR_FILE).exists()


def test_every_column_of_every_table_is_in_the_readme_s_metrics_table():
    text = (FOLDER / "src" / "starts_choice" / "evaluate" / "README.md").read_text()
    metrics = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", text, re.S | re.M).group(1)
    documented = set(re.findall(r"`([a-z_]+)`", metrics))
    for name, columns in TABLES.items():
        assert f"`{name}`" in metrics and not set(columns) - documented, (name, sorted(set(columns) - documented))


def test_the_metrics_and_bands_are_the_decided_ones():
    assert results.METRICS == ("m", "m_strict", "h", "names", "recall", "jaccard")
    assert list(results.BANDS) == ["<=32", "33-512", ">512"] and sum(len(b) for b in results.BANDS.values()) == 13
    assert results.GROUPS == ("known", "notsure", "recalled", "unknown")
    assert "M / (M + U + H)" in results.METRIC_MEANING["jaccard"] and results.METRIC_MEANING["recall"].startswith("M / (M + U)")


def test_loaders_refuse_what_is_not_a_complete_evaluate_run(data_root):
    with pytest.raises(UpstreamError, match="not a run of the evaluate step"):
        load_table("answer/x", "summary.csv")
    with pytest.raises(UpstreamError, match="no complete evaluate run"):
        load_table("evaluate/2000-01-01_qwen3-32b_none", "summary.csv")
    with pytest.raises(UpstreamError, match="not a table of the evaluate step"):
        load_table("evaluate/x", "other.csv")
