"""sources/starts_pool.py: per paper the candidate with the highest Recall among its first k forced starts, chosen
with the true authors (the pool before the pick); answer runs that do not fit are refused."""

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from starts_runs import IDS, INPUT

from analysis.score.answers import Answer
from analysis.score.pipeline import compute, load_score_experiment
from analysis.score.sources import SOURCES, has_own_baseline, only_part, starts_pool

SPEC = {"folder": "starts_choice", "inputs": [INPUT], "answer_tag": "s", "shards": 2, "first": 3, "best_by": "recall"}
# Candidate 0 of each paper (the fixture adds candidate 1 "Quin Wrong" and candidate 2 "Ann Lee" to every paper).
GREEDY = {"p1": ("Zed Nobody", "stop"),                  # true: Ann Lee, Bo Park, Cy Diaz, Di Evans -> "Ann Lee" is best (1/4)
          "p2": ("none", "stop"),                        # true: Eve Stone -> nobody names her: the earliest, candidate 0
          "p3": ("Flo Ward; Gus Hill", "stop"),          # true: Flo Ward, Gus Hill -> the greedy start is perfect
          "p4": ("Hal Young; Max Other", "stop"),        # true: Hal Young -> 1/2, against 0 and 0
          "p5": ("Ivy Chen; Jo K", "length"),            # true: Ivy Chen, Jo Kim -> the cut name is dropped: 1/2
          "p6": ("Lou Reed", "stop")}                    # true: Kay Moss -> nobody names her


def test_the_kind_is_registered_with_its_keys():
    assert SOURCES["starts_pool"] is starts_pool and not has_own_baseline("starts_pool") and only_part("starts_pool") is None
    assert starts_pool.KEYS == ("folder", "inputs", "answer_tag", "shards", "first", "best_by")
    starts_pool.check_section(SPEC, "x.yaml")
    for change in ({"answer_tag": ""}, {"shards": 0}, {"first": 0}, {"first": True}, {"first": "8"}, {"best_by": "coverage"},
                   {"inputs": []}, {"folder": "analysis"}):
        with pytest.raises(ConfigError):
            starts_pool.check_section({**SPEC, **change}, "x.yaml")


def test_the_best_candidate_is_the_one_with_the_highest_recall_and_the_earliest_of_a_tie():
    """The docstring's worked example."""
    authors = ["Ann Lee", "Bo Park"]
    pool = [{"text": "Zed Nobody", "finish_reason": "stop"}, {"text": "Ann Lee; Zed Nobody", "finish_reason": "stop"},
            {"text": "Ann Lee", "finish_reason": "stop"}, {"text": "Ann Lee; Cy Di", "finish_reason": "length"}]
    assert starts_pool.best_candidate(authors, pool, "recall") == 2
    assert starts_pool.best_candidate(authors, pool[:2], "recall") == 1
    assert starts_pool.best_candidate(authors, pool[:1], "recall") == 0
    assert starts_pool.best_candidate(authors, [pool[0], {"text": "", "finish_reason": "stop"}, pool[0]], "recall") == 0     # all 0: the first


def test_the_answer_of_a_paper_is_its_best_candidate(starts):
    runs = starts.answer_runs("s", GREEDY, model="qwen3-32b")
    got = starts_pool.load(SPEC, "qwen3-32b")
    assert got["answers"] == {"p1": [Answer("Ann Lee")], "p2": [Answer("none")], "p3": [Answer("Flo Ward; Gus Hill")],
                              "p4": [Answer("Hal Young; Max Other")], "p5": [Answer("Ivy Chen; Jo K", "length")], "p6": [Answer("Lou Reed")]}
    assert got["orders"] == dict.fromkeys(IDS, 1) and got["read_ids"] == IDS and got["partial"] is None and got["readers"] == {}
    assert got["answer_runs"] == runs and got["upstream_runs"] == runs and got["kind"] == "starts_pool" and got["folder"] == "starts_choice"
    assert got["settings"]["pool"] == {"papers": 6, "candidates": 18, "best_is_greedy": 5, "best_is_later": 1}
    assert got["settings"]["first"] == 3 and got["settings"]["n_candidates"] == 3 and "upper bound" in got["settings"]["reading"]


def test_only_the_first_k_candidates_are_in_the_pool(starts):
    starts.answer_runs("s", GREEDY, model="qwen3-32b")
    assert starts_pool.load({**SPEC, "first": 2}, "qwen3-32b")["answers"]["p1"] == [Answer("Zed Nobody")]     # "Ann Lee" is candidate 2
    assert starts_pool.load({**SPEC, "first": 1}, "qwen3-32b")["answers"]["p4"] == [Answer("Hal Young; Max Other")]


def test_answer_runs_that_do_not_fit_are_refused(starts):
    starts.answer_runs("s", GREEDY, model="qwen3-32b")
    with pytest.raises(UpstreamError, match="first is 4; the answer runs tagged s hold 3 candidates a paper"):
        starts_pool.load({**SPEC, "first": 4}, "qwen3-32b")
    with pytest.raises(UpstreamError):                                     # no run of that model
        starts_pool.load(SPEC, "qwen2.5-72b")
    with pytest.raises(UpstreamError):                                     # no run of that tag
        starts_pool.load({**SPEC, "answer_tag": "other"}, "qwen3-32b")


def test_runs_of_other_input_files_are_refused(starts):
    starts.answer_runs("s", GREEDY, model="qwen3-32b", sha=["0" * 64])
    with pytest.raises(UpstreamError, match="the answer runs read input files with the sha256"):
        starts_pool.load(SPEC, "qwen3-32b")


def test_a_pool_run_is_scored_against_candidate_0_of_the_same_runs(starts, tmp_path):
    """Another model than the one the input files store the greedy answer of: the baseline is candidate 0 of the same
    answer runs, each run named once in the run's upstream runs; the best of the pool is never below the baseline."""
    import yaml
    runs = starts.answer_runs("s", GREEDY, model="qwen2.5-72b")
    exp = dict(description="d", step="score", model="qwen2.5-72b", tag="pool", source={"kind": "starts_pool", **SPEC},
               baseline={"kind": "answer_runs", "answer_tag": "s", "shards": 2}, papers="all", bootstrap_n=50, bootstrap_level=0.95, seed=3)
    file = tmp_path / "score_pool.yaml"
    file.write_text(yaml.safe_dump(exp), encoding="utf-8")
    got = compute(load_score_experiment(file))
    assert got["upstream_runs"] == runs                                    # each run once, though source and baseline both read them
    rows = {r["paper_id"]: r for r in got["rows"]}
    assert all(r["method_recall"] >= r["baseline_recall"] for r in rows.values())
    assert rows["p1"]["baseline_recall"] == 0 and rows["p1"]["method_recall"] == 0.25 and rows["p1"]["orders"] == 1
    assert rows["p3"]["method_recall"] == 1 and rows["p5"]["method_recall"] == 0.5


def test_the_nine_pool_experiment_files_load_and_name_their_model_s_runs():
    """Three models x the first 8, 16 and all 32 starts: every file loads; Qwen3-32B's baseline is the stored greedy
    answer, another model's candidate 0 of the same answer runs."""
    from analysis.common.experiment import EXPERIMENTS_DIR
    files = sorted(EXPERIMENTS_DIR.glob("score_pool_*.yaml"))
    assert len(files) == 9
    seen = set()
    for f in files:
        exp = load_score_experiment(f)
        s, b = exp["source"], exp["baseline"]
        name = {8: "first8", 16: "first16", 32: "all"}[s["first"]]
        assert s["kind"] == "starts_pool" and s["best_by"] == "recall" and exp["tag"] == f"pool-{name}-v3" and exp["papers"] == "all"
        assert f.name.startswith(f"score_pool_{name}_v3")
        if exp["model"] == "qwen3-32b":
            assert b == {"kind": "inputs"}
        else:
            assert b == {"kind": "answer_runs", "answer_tag": s["answer_tag"], "shards": s["shards"]}
        seen.add((exp["model"], s["first"]))
    assert seen == {(m, k) for m in ("qwen3-32b", "qwen2.5-72b", "olmo-3.1-32b") for k in (8, 16, 32)}
