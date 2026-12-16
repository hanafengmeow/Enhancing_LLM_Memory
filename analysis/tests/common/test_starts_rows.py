"""starts_rows.py: the section's values are checked; the choose rows are read cut down to the named columns (no token
lists); a named subset of the shards is read alone and an incomplete set is refused; smoke folders and a started
folder beside a complete one never count; runs of another model, other input files or another question are refused."""

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from starts_runs import IDS, INPUT

from analysis.common.starts_rows import REPLY_COLUMNS, check_section, load_choose_rows, partial_of

SPEC = {"folder": "starts_choice", "inputs": [INPUT], "choose_tag": "n", "shards": 3, "read_shards": "all"}
REPLIES = {pid: [f"Name {pid}", ("none", "stop")] for pid in IDS}


@pytest.mark.parametrize("change", [{"folder": "analysis"}, {"folder": "nowhere"}, {"inputs": []}, {"inputs": "papers.jsonl"},
                                    {"inputs": [INPUT, INPUT]}, {"choose_tag": " "}, {"shards": 0}, {"shards": True}, {"shards": "3"},
                                    {"read_shards": "some"}, {"read_shards": []}, {"read_shards": [1, 1]}, {"read_shards": [4]},
                                    {"read_shards": [0]}, {"read_shards": 2}])
def test_a_section_with_a_wrong_value_is_refused(change):
    check_section(SPEC, "x.yaml")
    check_section({**SPEC, "read_shards": [3, 1]}, "x.yaml")
    with pytest.raises(ConfigError):
        check_section({**SPEC, **change}, "x.yaml")


def test_the_rows_are_read_without_their_token_lists(starts):
    """Every paper of the inputs with its true authors and stored greedy answer; each reply cut down to the columns
    named: the 512 token ids and log probabilities a row carries are never kept."""
    refs = starts.choose("n", 3, REPLIES, "people", "people/x")
    got = load_choose_rows(SPEC, "qwen3-32b", "people", REPLY_COLUMNS)
    assert got["runs"] == refs and got["read_ids"] == IDS and got["ignored"] == [] and got["papers_sha256"] == starts.sha
    assert [p["paper_id"] for p in got["papers"]] == IDS and got["papers"][0]["authors"] == ["Ann Lee", "Bo Park", "Cy Diaz", "Di Evans"]
    assert set(got["papers"][0]) == {"paper_id", "part", "group", "citation_bin", "block_id", "greedy_text", "greedy_finish", "authors"}
    assert got["questions"]["p4"] == [{"paper_id": "p4", "order": 0, "generated_text": "Name p4", "finish_reason": "stop"},
                                      {"paper_id": "p4", "order": 1, "generated_text": "none", "finish_reason": "stop"}]
    assert all(set(r) == set(REPLY_COLUMNS) for rows in got["questions"].values() for r in rows)
    assert got["inputs"][0]["file"] == f"starts_choice/data/inputs/{INPUT}" and got["settings"]["options_run"] == "people/x"


def test_an_incomplete_set_is_refused_unless_the_shards_are_named(starts):
    """Shard 2 of 3 is missing: ``all`` is refused; the section that names shards 1 and 3 reads their papers (p1, p4
    and p3, p6), and a named shard that is missing is refused too."""
    starts.choose("n", 3, REPLIES, "people", "people/x", skip=(2,))
    with pytest.raises(UpstreamError, match="shard 2 of 3 is missing"):
        load_choose_rows(SPEC, "qwen3-32b", "people", REPLY_COLUMNS)
    got = load_choose_rows({**SPEC, "read_shards": [3, 1]}, "qwen3-32b", "people", REPLY_COLUMNS)
    assert got["read_ids"] == ["p1", "p3", "p4", "p6"] and sorted(got["questions"]) == ["p1", "p3", "p4", "p6"]
    assert [r.split("-s")[1] for r in got["runs"]] == ["3of3", "1of3"] and got["read_shards"] == [3, 1]
    assert partial_of(got) == [3, 1] and partial_of({"read_shards": "all"}) is None
    with pytest.raises(UpstreamError, match="shard 2 of 3 is missing"):
        load_choose_rows({**SPEC, "read_shards": [1, 2]}, "qwen3-32b", "people", REPLY_COLUMNS)


def test_a_started_folder_and_smoke_folders_are_never_read(starts):
    """The cluster's folders (2026-12-14): shard 2 under two dates, started on the first and complete on the second;
    smoke runs of another total (-s2of455) and of longer tags (-p2, -cap512). The complete folder of each shard is
    read; the started one is listed as ignored; of two complete folders of a shard the earlier is read (the user,
    2026-12-15), the later is listed as ignored."""
    starts.choose("n", 3, REPLIES, "people", "people/x", skip=(2,))
    starts.choose("n", 3, {}, "people", "people/x", skip=(1, 3), date="2026-12-08", status="started")
    second = starts.choose("n", 3, REPLIES, "people", "people/x", skip=(1, 3), date="2026-12-10")
    starts.choose("n", 455, {"p2": ["SMOKE"]}, "people", "people/x", skip=tuple(k for k in range(1, 456) if k != 2))
    for tag in ("n-p2", "n-cap512", "n-rtxsmoke"):
        starts.choose(tag, 3, {pid: ["SMOKE"] for pid in IDS}, "people", "people/x")
    got = load_choose_rows(SPEC, "qwen3-32b", "people", REPLY_COLUMNS)
    assert got["runs"][1] == second[0] and got["ignored"] == ["choose/2026-12-08_qwen3-32b_n-s2of3"]
    assert all(r["generated_text"] != "SMOKE" for rows in got["questions"].values() for r in rows) and len(got["questions"]) == 6
    later = starts.choose("n", 3, {pid: ["LATER"] for pid in IDS}, "people", "people/x", skip=(1, 3), date="2026-12-11")
    got = load_choose_rows(SPEC, "qwen3-32b", "people", REPLY_COLUMNS)
    assert got["runs"][1] == second[0] and got["ignored"] == [later[0], "choose/2026-12-08_qwen3-32b_n-s2of3"]
    assert all(r["generated_text"] != "LATER" for rows in got["questions"].values() for r in rows)


def test_runs_that_are_not_what_the_section_names_are_refused(starts):
    starts.choose("n", 3, REPLIES, "people", "people/x")
    with pytest.raises(UpstreamError, match="ask about a people run, a lists run's options are read here"):
        load_choose_rows(SPEC, "qwen3-32b", "lists", REPLY_COLUMNS)
    with pytest.raises(UpstreamError, match="shard 1 of 3 is missing"):                  # another model has no such runs
        load_choose_rows(SPEC, "qwen2.5-72b", "people", REPLY_COLUMNS)
    with pytest.raises(ConfigError, match="input files missing"):
        load_choose_rows({**SPEC, "inputs": ["papers_other.jsonl"]}, "qwen3-32b", "people", REPLY_COLUMNS)
    starts.choose("o", 3, REPLIES, "people", "people/x", sha=["0" * 64])
    with pytest.raises(UpstreamError, match="read input files with the sha256 \\['00000000'\\]"):
        load_choose_rows({**SPEC, "choose_tag": "o"}, "qwen3-32b", "people", REPLY_COLUMNS)
    starts.choose("m", 3, REPLIES, "people", "people/x", model="qwen2.5-72b")
    for d in (starts.folder / "data" / "runs" / "choose").glob("*qwen2.5-72b_m-s*"):     # the folder says 72B, its card another model
        d.rename(d.with_name(d.name.replace("qwen2.5-72b", "qwen3-32b")))
    with pytest.raises(UpstreamError, match="were made with 'qwen2.5-72b', this run names 'qwen3-32b'"):
        load_choose_rows({**SPEC, "choose_tag": "m"}, "qwen3-32b", "people", REPLY_COLUMNS)
