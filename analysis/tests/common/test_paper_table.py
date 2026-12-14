"""paper_table.py: the one table of papers every score source reads (starts_choice's input files): each paper's part,
group, citation bin, author block, true authors and stored greedy answer, in the files' order; the section's two keys
are checked; a missing file is refused; another experiment's papers are compared with the table's true authors."""

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.files import sha256_file
from shared_core.common.runs import UpstreamError
from starts_runs import IDS, INPUT, PAPERS

from analysis.common.paper_table import PAPER_FIELDS, TABLE_KEYS, check_same_papers, check_table_keys, load_paper_table

SPEC = {"folder": "starts_choice", "inputs": [INPUT]}


@pytest.mark.parametrize("change", [{"folder": "analysis"}, {"folder": "nowhere"}, {"inputs": []}, {"inputs": INPUT}, {"inputs": [INPUT, INPUT]},
                                    {"inputs": [""]}, {"inputs": [3]}])
def test_a_section_with_a_wrong_value_is_refused(change):
    assert TABLE_KEYS == ("folder", "inputs")
    check_table_keys(SPEC, "x.yaml")
    with pytest.raises(ConfigError):
        check_table_keys({**SPEC, **change}, "x.yaml")


def test_the_table_holds_every_paper_of_the_input_files_in_their_order(starts):
    got = load_paper_table("starts_choice", [INPUT])
    assert [p["paper_id"] for p in got["papers"]] == IDS and all(set(p) == {*PAPER_FIELDS, "authors"} for p in got["papers"])
    p5 = got["papers"][4]
    assert (p5["part"], p5["group"], p5["citation_bin"], p5["block_id"], p5["authors"]) == ("test", "recalled", "4097+", 5, ["Ivy Chen", "Jo Kim"])
    assert (p5["greedy_text"], p5["greedy_finish"]) == ("Ivy Chen; Jo Kim; Ka", "length")
    assert got["sha256"] == [sha256_file(starts.inputs / INPUT)] == starts.sha
    assert got["inputs"] == [{"file": f"starts_choice/data/inputs/{INPUT}", "sha256": starts.sha[0]}]
    lines = (starts.inputs / INPUT).read_text(encoding="utf-8").splitlines(keepends=True)
    (starts.inputs / "first.jsonl").write_text("".join(lines[:2]), encoding="utf-8")
    (starts.inputs / "rest.jsonl").write_text("".join(lines[2:]), encoding="utf-8")
    two = load_paper_table("starts_choice", ["rest.jsonl", "first.jsonl"])                          # the files' order is the papers' order
    assert [p["paper_id"] for p in two["papers"]] == IDS[2:] + IDS[:2] and len(two["sha256"]) == 2
    with pytest.raises(ConfigError, match="input files missing: .*nowhere.jsonl"):
        load_paper_table("starts_choice", [INPUT, "nowhere.jsonl"])


def test_another_experiment_s_papers_are_compared_with_the_table(starts):
    """p3's true authors in the table: Flo Ward, Gus Hill. A file that gives p3 the same list fits; one that gives
    another list, the same names in another order, or a paper the table lacks, is refused."""
    table = load_paper_table("starts_choice", [INPUT])["papers"]
    check_same_papers(table, {p[0]: list(p[5]) for p in PAPERS[2:5]}, "pairs.jsonl")                # a part of the table's papers
    check_same_papers(table, {}, "pairs.jsonl")
    with pytest.raises(UpstreamError, match="pairs.jsonl: 1 paper\\(s\\) have other true authors than the paper table \\(the first: p3\\)"):
        check_same_papers(table, {"p3": ["Flo Ward", "G. Hill"], "p4": ["Hal Young"]}, "pairs.jsonl")
    with pytest.raises(UpstreamError, match="have other true authors"):
        check_same_papers(table, {"p3": ["Gus Hill", "Flo Ward"]}, "pairs.jsonl")
    with pytest.raises(UpstreamError, match="pairs.jsonl: 2 paper\\(s\\) are not in the paper table \\(the first: p7\\)"):
        check_same_papers(table, {"p9": ["A B"], "p7": ["C D"], "p3": ["Flo Ward", "Gus Hill"]}, "pairs.jsonl")
