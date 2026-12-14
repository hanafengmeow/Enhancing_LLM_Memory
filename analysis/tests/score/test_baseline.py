"""baseline.py: the same model's own greedy answer. Qwen3-32B: the answer the input files store; any other model:
candidate 0 of its forced-starts answer runs; a steering source: the unpushed answer of its own answers run
(same_run); the kind that does not fit the model or the source is refused when the experiment file is loaded
(check_section), runs that do not fit the source when they are read (load_baseline)."""

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from starts_runs import IDS, PAPERS

from analysis.score import baseline
from analysis.score.sources import SOURCES, has_own_baseline

from .conftest import GREEDY_72B

RUNS = {"kind": "answer_runs", "answer_tag": "s", "shards": 2}


def _source(starts, **change):
    papers = [{"paper_id": p[0], "greedy_text": p[6], "greedy_finish": p[7]} for p in PAPERS]
    return {"papers": papers, "folder": "starts_choice", "papers_sha256": starts.sha, "answer_runs": None, **change}


def test_the_kind_must_fit_the_model():
    baseline.check_section({"kind": "inputs"}, "qwen3-32b", "x.yaml", False)
    baseline.check_section(RUNS, "qwen2.5-72b", "x.yaml", False)
    with pytest.raises(ConfigError, match="do not store the greedy answer of qwen2.5-72b: its baseline kind is answer_runs"):
        baseline.check_section({"kind": "inputs"}, "qwen2.5-72b", "x.yaml", False)
    with pytest.raises(ConfigError, match="store the greedy answer of qwen3-32b: its baseline kind is inputs"):
        baseline.check_section(RUNS, "qwen3-32b", "x.yaml", False)
    for change in ({"answer_tag": ""}, {"shards": 0}, {"shards": True}):
        with pytest.raises(ConfigError):
            baseline.check_section({**RUNS, **change}, "qwen2.5-72b", "x.yaml", False)
    assert set(baseline.KINDS) == {"inputs", "answer_runs", "same_run"} and baseline.KINDS["answer_runs"] == ("answer_tag", "shards")


def test_same_run_is_the_baseline_of_a_source_with_its_own_unpushed_answers_and_of_no_other():
    """A steering source (bipo_answers, caa_answers) hands over the unpushed answers of its own run: same_run, whatever
    the model, and neither the stored greedy answer (another job, other batches) nor answer runs. A forced-starts
    source has no unpushed setting: same_run is refused there."""
    assert baseline.KINDS["same_run"] == ()
    for model in ("qwen3-32b", "qwen2.5-72b"):
        baseline.check_section({"kind": "same_run"}, model, "x.yaml", True)
        with pytest.raises(ConfigError, match="same_run is the baseline of a source whose answers run holds an unpushed setting; this "
                                              "source has none: its baseline kind is inputs or answer_runs"):
            baseline.check_section({"kind": "same_run"}, model, "x.yaml", False)
    for spec, model in (({"kind": "inputs"}, "qwen3-32b"), (RUNS, "qwen2.5-72b")):
        with pytest.raises(ConfigError, match="the source's answers run holds its own unpushed answers: its baseline kind is same_run"):
            baseline.check_section(spec, model, "x.yaml", True)


def test_the_kind_is_fitted_to_every_registered_source_when_the_file_is_loaded():
    """The one place where the kind is fitted to the source (check_section with sources.has_own_baseline, called by
    pipeline.load_score_experiment; load_baseline does not repeat it): for every registered kind, same_run exactly
    when its module hands over its own baseline, so a steering source is never scored against another job's answer."""
    for kind in SOURCES:
        own = has_own_baseline(kind)
        assert own == (kind in ("bipo_answers", "caa_answers"))
        for spec, model in (({"kind": "same_run"}, "qwen3-32b"), ({"kind": "inputs"}, "qwen3-32b"), (RUNS, "qwen2.5-72b")):
            if own == (spec["kind"] == "same_run"):
                baseline.check_section(spec, model, f"{kind}.yaml", own)
            else:
                with pytest.raises(ConfigError, match=f"{kind}.yaml: .*baseline kind is"):
                    baseline.check_section(spec, model, f"{kind}.yaml", own)


def test_the_same_run_baseline_is_what_the_source_hands_over(starts):
    own = {"p3": ("Flo Ward", "stop"), "p5": ("Ivy Chen; Jo Ki", "length")}
    source = {**_source(starts), "kind": "bipo_answers", "baseline_answers": own}
    got = baseline.load_baseline({"kind": "same_run"}, "qwen3-32b", source)
    assert got == {"answers": own, "source": "same_run", "upstream_runs": []} and got["answers"] is not own
    for without in (_source(starts), {**_source(starts), "baseline_answers": None}):               # a source that hands none over
        with pytest.raises(UpstreamError, match="the baseline kind same_run does not fit the source bipo_answers: .*handed over none"):
            baseline.load_baseline({"kind": "same_run"}, "qwen3-32b", {**without, "kind": "bipo_answers"})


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
