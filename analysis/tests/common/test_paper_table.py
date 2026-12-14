"""paper_table.py: the paper table is every paper of starts_choice's input files with its part, group, bin, author
block, true authors and stored greedy answer; a missing file and a wrong section are refused, and so is a nested
``paper_table`` mapping that is not exactly the two keys with fitting values; another experiment's papers must be
papers of the table with the same true authors."""

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from starts_runs import IDS, INPUT, PAPERS

from analysis.common.paper_table import (PAPER_FIELDS, TABLE_KEYS, check_same_papers, check_table_keys, check_table_section,
                                         load_paper_table)


def test_the_table_is_every_paper_of_the_input_files(starts):
    got = load_paper_table("starts_choice", [INPUT])
    assert [p["paper_id"] for p in got["papers"]] == IDS and all(set(p) == {*PAPER_FIELDS, "authors"} for p in got["papers"])
    p1 = got["papers"][0]
    assert (p1["part"], p1["group"], p1["citation_bin"], p1["block_id"]) == ("tune", "known", "0-2", 1)
    assert p1["authors"] == ["Ann Lee", "Bo Park", "Cy Diaz", "Di Evans"]
    assert (p1["greedy_text"], p1["greedy_finish"]) == ("Zed Nobody; Ann Lee; Zed Nobody", "stop")
    assert got["sha256"] == starts.sha and got["inputs"] == [{"file": f"starts_choice/data/inputs/{INPUT}", "sha256": starts.sha[0]}]


def test_a_missing_file_is_refused(starts):
    with pytest.raises(ConfigError, match="input files missing: .*papers_none.jsonl"):
        load_paper_table("starts_choice", [INPUT, "papers_none.jsonl"])


@pytest.mark.parametrize("change", [{"folder": "analysis"}, {"folder": "nowhere"}, {"inputs": []}, {"inputs": INPUT}, {"inputs": [INPUT, INPUT]},
                                    {"inputs": [" "]}, {"inputs": [3]}])
def test_a_section_with_a_wrong_value_is_refused(change):
    spec = {"folder": "starts_choice", "inputs": [INPUT]}
    assert tuple(spec) == TABLE_KEYS
    check_table_keys(spec, "x.yaml")
    with pytest.raises(ConfigError):
        check_table_keys({**spec, **change}, "x.yaml")


def test_a_nested_paper_table_mapping_holds_exactly_the_two_keys():
    """The ``paper_table`` of a steering or a gen-select section (score/rows/): a mapping with ``folder`` and
    ``inputs``, both and nothing else, each value checked as in a forced-starts section; the message names the place."""
    table = {"folder": "starts_choice", "inputs": [INPUT]}
    check_table_section(table, "x.yaml: source: paper_table")
    for wrong, message in ((None, "x.yaml: source: paper_table: missing keys \\['folder', 'inputs'\\] \\(every key is required\\)"),
                           ({"folder": "starts_choice"}, "x.yaml: source: paper_table: missing keys \\['inputs'\\] \\(every key is required\\)"),
                           ("starts_choice", "x.yaml: source: paper_table: expected a mapping, got str"),
                           ({**table, "part": "test"}, "x.yaml: source: paper_table: unknown keys \\['part'\\]; allowed: folder, inputs"),
                           ({**table, "inputs": []}, "x.yaml: source: paper_table: inputs must be a list of different file names"),
                           ({**table, "folder": "nowhere"}, "nowhere")):
        with pytest.raises(ConfigError, match=message):
            check_table_section(wrong, "x.yaml: source: paper_table")


def test_other_papers_or_other_true_authors_are_refused():
    """Another experiment's papers file: a subset of the table with the same true authors passes; a paper the table
    lacks, or a paper with other true authors (here: the same authors in another order), is refused."""
    table = [{"paper_id": p[0], "authors": p[5]} for p in PAPERS]
    check_same_papers(table, {"p1": ["Ann Lee", "Bo Park", "Cy Diaz", "Di Evans"], "p2": ["Eve Stone"]}, "papers.csv")
    check_same_papers(table, {}, "papers.csv")
    with pytest.raises(UpstreamError, match="papers.csv: 2 paper\\(s\\) are not in the paper table \\(the first: p7\\)"):
        check_same_papers(table, {"p1": ["Ann Lee", "Bo Park", "Cy Diaz", "Di Evans"], "p9": ["A"], "p7": ["B"]}, "papers.csv")
    with pytest.raises(UpstreamError, match="papers.csv: 1 paper\\(s\\) have other true authors than the paper table \\(the first: p1\\)"):
        check_same_papers(table, {"p1": ["Bo Park", "Ann Lee", "Cy Diaz", "Di Evans"], "p2": ["Eve Stone"]}, "papers.csv")
