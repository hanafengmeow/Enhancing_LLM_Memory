"""baseline.py: the same model's own greedy answer. Qwen3-32B: the answer the input files store; any other model:
candidate 0 of its forced-starts answer runs; the kind that does not fit the model, and runs that do not fit the
source, are refused."""

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from starts_runs import IDS, PAPERS

from analysis.score import baseline

from .conftest import GREEDY_72B

RUNS = {"kind": "answer_runs", "answer_tag": "s", "shards": 2}


def _source(starts, **change):
    papers = [{"paper_id": p[0], "greedy_text": p[6], "greedy_finish": p[7]} for p in PAPERS]
    return {"papers": papers, "folder": "starts_choice", "papers_sha256": starts.sha, "answer_runs": None, **change}


def test_the_kind_must_fit_the_model():
    baseline.check_section({"kind": "inputs"}, "qwen3-32b", "x.yaml")
    baseline.check_section(RUNS, "qwen2.5-72b", "x.yaml")
    with pytest.raises(ConfigError, match="do not store the greedy answer of qwen2.5-72b: its baseline kind is answer_runs"):
        baseline.check_section({"kind": "inputs"}, "qwen2.5-72b", "x.yaml")
    with pytest.raises(ConfigError, match="store the greedy answer of qwen3-32b: its baseline kind is inputs"):
        baseline.check_section(RUNS, "qwen3-32b", "x.yaml")
    for change in ({"answer_tag": ""}, {"shards": 0}, {"shards": True}):
        with pytest.raises(ConfigError):
            baseline.check_section({**RUNS, **change}, "qwen2.5-72b", "x.yaml")
    assert set(baseline.KINDS) == {"inputs", "answer_runs"} and baseline.KINDS["answer_runs"] == ("answer_tag", "shards")


def test_qwen3_32b_s_baseline_is_the_stored_greedy_answer(starts):
    got = baseline.load_baseline({"kind": "inputs"}, "qwen3-32b", _source(starts))
    assert got["answers"]["p1"] == ("Zed Nobody; Ann Lee; Zed Nobody", "stop") and got["answers"]["p5"] == ("Ivy Chen; Jo Kim; Ka", "length")
    assert list(got["answers"]) == IDS and got["source"] == "inputs" and got["upstream_runs"] == []


def test_another_model_s_baseline_is_candidate_0_of_its_answer_runs(starts):
    runs = starts.answer_runs("s", GREEDY_72B)
    got = baseline.load_baseline(RUNS, "qwen2.5-72b", _source(starts, answer_runs=runs))
    assert got["answers"] == GREEDY_72B and got["source"] == runs and got["upstream_runs"] == runs
    assert baseline.load_baseline(RUNS, "qwen2.5-72b", _source(starts))["answers"]["p5"] == ("Ivy Chen; Jo K", "length")


def test_answer_runs_that_do_not_fit_are_refused(starts):
    runs = starts.answer_runs("s", GREEDY_72B)
    with pytest.raises(UpstreamError, match="the source's options were made from the answer runs \\['answer/other'\\]"):
        baseline.load_baseline(RUNS, "qwen2.5-72b", _source(starts, answer_runs=["answer/other"]))
    with pytest.raises(UpstreamError, match="read input files with the sha256 .*the input files read here have \\['00000000'\\]"):
        baseline.load_baseline(RUNS, "qwen2.5-72b", _source(starts, papers_sha256=["0" * 64]))
    with pytest.raises(UpstreamError, match="shard 1 of 2 is missing: no run tagged nowhere-s1of2"):
        baseline.load_baseline({**RUNS, "answer_tag": "nowhere"}, "qwen2.5-72b", _source(starts))
    starts.answer_runs("r", GREEDY_72B, rank=2)                                    # candidate 0 is not the most likely start
    with pytest.raises(UpstreamError, match="candidate 0 has a start of rank other than 1"):
        baseline.load_baseline({**RUNS, "answer_tag": "r"}, "qwen2.5-72b", _source(starts))
    assert runs == [f"answer/2026-12-08_qwen2.5-72b_s-s{k}of2" for k in (1, 2)]
