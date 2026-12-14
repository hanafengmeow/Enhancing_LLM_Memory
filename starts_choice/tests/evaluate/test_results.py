"""The evaluate step's tables as files: the writer's refusals, missing values, the loaders and the documentation of
every column."""

import math
import re
from pathlib import Path

import pytest

from shared_core.common.runs import UpstreamError

from starts_choice.evaluate import results
from starts_choice.evaluate.results import BIN_COLUMNS, BINS_FILE, TABLES, load_table, run_readme, write_table

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/


def _row(**change):
    return {**{k: 1 for k in BIN_COLUMNS}, "part": "test", "group": "known", "citation_bin": "0-2", **change}


def test_a_table_is_written_with_its_documented_columns_in_order(tmp_path):
    write_table(tmp_path, BINS_FILE, [_row(d_m_low=math.nan, d_m_high=None), _row(d_m=0.5)])
    lines = (tmp_path / BINS_FILE).read_text().splitlines()
    assert lines[0].split(",") == list(BIN_COLUMNS)
    first = dict(zip(lines[0].split(","), lines[1].split(",")))
    assert first["d_m_low"] == "" and first["d_m_high"] == "" and first["citation_bin"] == "0-2"     # missing: empty, never nan
    assert dict(zip(lines[0].split(","), lines[2].split(",")))["d_m"] == "0.5"


def test_a_row_with_other_columns_and_an_empty_table_are_refused(tmp_path):
    with pytest.raises(ValueError, match="\\['surprise'\\]"):
        write_table(tmp_path, BINS_FILE, [_row(surprise=1)])
    with pytest.raises(ValueError, match="\\['papers'\\]"):
        write_table(tmp_path, BINS_FILE, [{k: v for k, v in _row().items() if k != "papers"}])
    with pytest.raises(ValueError, match="no rows"):
        write_table(tmp_path, BINS_FILE, [])
    assert not (tmp_path / BINS_FILE).exists()


def test_every_column_of_every_table_is_in_the_readme_s_metrics_table():
    text = (FOLDER / "src" / "starts_choice" / "evaluate" / "README.md").read_text()
    metrics = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", text, re.S | re.M).group(1)
    documented = set(re.findall(r"`([a-z_0-9]+)`", metrics))
    for name, columns in TABLES.items():
        assert f"`{name}`" in metrics and not set(columns) - documented, (name, sorted(set(columns) - documented))
    assert run_readme({"run_id": "x"}).startswith("# x")


def test_the_metrics_bands_and_bins_are_the_decided_ones():
    """docs/decisions.md, 2026-11-30: M/(M+U) is Coverage, 1 - HR2 = M/(M+U+H) is Recall."""
    assert results.METRICS == ("m", "m_strict", "h", "names", "coverage", "recall")
    assert list(results.BANDS) == ["<=32", "33-512", ">512"] and len(results.BINS) == 13
    assert results.GROUPS == ("known", "notsure", "recalled", "unknown") and results.PARTS == ("build", "tune", "test")
    assert "M / (M + U + H)" in results.METRIC_MEANING["recall"] and results.METRIC_MEANING["coverage"].startswith("M / (M + U)")
    assert list(results.ANSWERS) == ["greedy", "once", "method", "probable"] and "the number it wrote" in results.ANSWERS["method"]


def test_loaders_refuse_what_is_not_a_complete_evaluate_run(data_root):
    with pytest.raises(UpstreamError, match="not a run of the evaluate step"):
        load_table("answer/x", "summary.csv")
    with pytest.raises(UpstreamError, match="no complete evaluate run"):
        load_table("evaluate/2000-01-01_qwen3-32b_none", "summary.csv")
    with pytest.raises(UpstreamError, match="not a table of the evaluate step"):
        load_table("evaluate/x", "other.csv")


def test_the_readme_of_another_model_s_run_says_whose_groups_it_splits_by():
    """Code review of ed5fded5: a run whose greedy answer comes from another model's answer runs says that the parts and
    groups are Qwen3-32B's (Step 1); a run of the inputs' model does not."""
    other = run_readme({"run_id": "x", "settings": {"greedy_source": ["answer/a-s1of2", "answer/a-s2of2"]}})
    assert "parts and groups (known, notsure, recalled, unknown) are Qwen3-32B's" in other
    assert "answer/a-s1of2, answer/a-s2of2" in other
    for card in ({"run_id": "x", "settings": {"greedy_source": "inputs"}}, {"run_id": "x", "settings": {}}):
        assert "are Qwen3-32B's, from its Step 1" not in run_readme(card)


def test_the_method_s_answers_of_a_paper_are_read_without_the_true_authors():
    """What a reader of the choose runs gets for one paper: per order the option behind the number the model wrote
    (None for no number of the question), and its text as scored; a paper that was not asked has one answer, its one
    option, or the empty answer without any."""
    options = [{"option": 1, "names": ["Ann Lee", "Bo Park"]}, {"option": 2, "names": ["Zed Nobody"]}]
    questions = [{"generated_text": "2", "n_options": 2, "shown": [2, 1]},        # number 2 is place 2 of the order shown: option 1
                 {"generated_text": " 1 ", "n_options": 2, "shown": [2, 1]},      # number 1: option 2
                 {"generated_text": "3", "n_options": 2, "shown": [1, 2]},        # no number of the question
                 {"generated_text": "Ann Lee", "n_options": 2, "shown": [1, 2]}]  # not a number
    assert results.chosen_options(options, questions) == [1, 2, None, None]
    assert results.method_answers(options, questions) == ["Ann Lee; Bo Park", "Zed Nobody", "", ""]
    assert results.option_answer(options, 2) == "Zed Nobody" and results.option_answer(options, None) == ""
    assert results.method_answers(options[:1], []) == ["Ann Lee; Bo Park"] and results.method_answers([], []) == [""]
    assert results.chosen_options(options[1:], []) == [2] and results.chosen_options([], [], "probable") == [None]
    with pytest.raises(ValueError, match="unknown reading"):
        results.chosen_options(options, questions, "voted")


def test_each_name_once():
    """REPEAT_RULE: the same text (on one line, single spaces, no final full stop) once, at its first place; two
    spellings of one person stay two names; the last name of a cut answer is left out before."""
    assert results.names_once(["Ann Lee", "Bo  Park", "Ann Lee.", "A. Lee", "Bo Park"]) == ["Ann Lee", "Bo Park", "A. Lee"]
    assert results.once("Ann Lee; Bo Park; Ann Lee; Bo Park; Ann L", "length") == "Ann Lee; Bo Park"
    assert results.once("Ann Lee; Bo Park; Ann Lee", "stop") == "Ann Lee; Bo Park" and results.once("", "stop") == ""
    assert results.SHOWN_JOIN == "; "
