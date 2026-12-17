"""pipeline.py: the experiment file is checked at every level; ``compute`` scores the list question and the names
question end to end on the six papers, and a steering test run (BiPO's, CAA's) on its three test papers against the
unpushed answers of the same run; ``run_score`` writes the run once; what does not fit is refused before a run folder
exists; the modules import no scipy and no model library."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.runs import RunConfigError, UpstreamError, read_run_card
from steer_runs import BIPO_SETTING, BIPO_SPEC, CAA_SETTING, CAA_SPEC, answers, bipo_run, caa_copy

from analysis.score import pipeline
from analysis.score.answers import NO_READER
from analysis.score.results import BIN_COLUMNS, PAPER_COLUMNS, load_table
from analysis.score.sources import SOURCES

from .conftest import GREEDY_72B, LABELS, LISTS_SOURCE, NAMES_SOURCE

RUNS = {"kind": "answer_runs", "answer_tag": "s", "shards": 2}
BIPO = dict(source={"kind": "bipo_answers", **BIPO_SPEC}, baseline={"kind": "same_run"}, papers="test")
CAA = dict(source={"kind": "caa_answers", **CAA_SPEC}, baseline={"kind": "same_run"}, papers="test")
# A finished starts_names run of the repository (its card is in git): the rules such a run recorded.
STORED_NAMES_RUN = Path(__file__).resolve().parents[2] / "data" / "runs" / "score" / "2026-12-14_qwen2.5-72b_names-first8-v3" / "run.json"


def _runs(starts):
    return sorted(p.name for p in (starts.root / "analysis" / "data" / "runs").glob("score/*"))


@pytest.mark.parametrize("change", [
    {"seed": -1}, {"seed": True}, {"bootstrap_n": 0}, {"bootstrap_level": 1}, {"bootstrap_level": "0.95"}, {"papers": "dev"},
    {"papers": None}, {"extra": 1}, {"step": "evaluate"}, {"model": "no-such-model"}, {"tag": ""},
    {"source": "starts_lists"}, {"source": {**LISTS_SOURCE, "kind": "gen_select"}}, {"source": {**LISTS_SOURCE, "labels_tag": "t"}},
    {"source": {k: v for k, v in LISTS_SOURCE.items() if k != "lists_tag"}}, {"source": {**LISTS_SOURCE, "read_shards": [7]}},
    {"source": NAMES_SOURCE | {"labels_tag": ""}}, {"baseline": {"kind": "greedy"}}, {"baseline": RUNS},
    {"baseline": {"kind": "inputs", "answer_tag": "s"}}, {"model": "qwen2.5-72b"}, {"model": "qwen2.5-72b", "baseline": {"kind": "answer_runs"}},
    {"baseline": {"kind": "same_run"}}])                                             # a forced-starts source has no unpushed setting
def test_a_wrong_experiment_file_is_refused(make_exp, change):
    exp = pipeline.load_score_experiment(make_exp())
    assert exp["source"]["kind"] == "starts_lists" and exp["baseline"] == {"kind": "inputs"}
    assert pipeline.load_score_experiment(make_exp(source=NAMES_SOURCE, model="qwen2.5-72b", baseline=RUNS))["papers"] == "all"
    with pytest.raises(ConfigError):
        pipeline.load_score_experiment(make_exp(**change))


@pytest.mark.parametrize("change", [
    {"baseline": {"kind": "inputs"}}, {"baseline": RUNS}, {"baseline": {"kind": "same_run", "answer_tag": "s"}},   # never another job's answer
    {"papers": "all"}, {"papers": "tune"},                                                                          # the run holds the test part alone
    {"source": {**BIPO["source"], "choose_tag": "c"}}, {"source": {k: v for k, v in BIPO["source"].items() if k != "paper_table"}},
    {"source": {**BIPO["source"], "paper_table": {**BIPO_SPEC["paper_table"], "part": "test"}}},
    {"source": {**BIPO["source"], "setting": "baseline"}}, {"source": {**BIPO["source"], "folder": "starts_choice"}},
    {"source": {**CAA["source"], "folder": "bipo"}}, {"source": {**CAA["source"], "input": "a/b.jsonl.gz"}}])
def test_a_wrong_experiment_file_of_a_steering_run_is_refused(make_exp, change):
    for good in (BIPO, CAA, {**BIPO, "model": "qwen2.5-72b"}):                      # same_run whatever the model
        exp = pipeline.load_score_experiment(make_exp(**good))
        assert exp["baseline"] == {"kind": "same_run"} and exp["papers"] == "test"
    with pytest.raises(ConfigError):
        pipeline.load_score_experiment(make_exp(**{**BIPO, **change}))
    with pytest.raises(ConfigError, match="its baseline kind is same_run \\(a pushed and an unpushed answer are compared within one job\\)"):
        pipeline.load_score_experiment(make_exp(**{**CAA, "baseline": {"kind": "inputs"}}))
    with pytest.raises(ConfigError, match="a caa_answers source's run holds the test part alone: papers is test"):
        pipeline.load_score_experiment(make_exp(**{**CAA, "papers": "all"}))


def test_the_final_answer_rule_a_run_records_is_its_source_s(asked_lists, make_exp):
    """A starts_names run records the rules the finished run names-first8-v3 of Qwen2.5-72B recorded, the same texts in
    the same order (its readers' label and their scope). A run of any other kind differs from it in one line: no
    reader took part, so "final answer" says that every answer is read as written (before 2026-12-14's cleanup every
    kind recorded the readers' line)."""
    stored = json.loads(STORED_NAMES_RUN.read_text(encoding="utf-8"))["settings"]["rules"]
    names = pipeline.rules_of("starts_names")
    assert names == stored and list(names) == list(stored)
    assert stored["final answer"].startswith("decided by a reader's label (final_answer), never by a rule; scope: ")
    for kind in set(SOURCES) - {"starts_names"}:
        rules = pipeline.rules_of(kind)
        assert list(rules) == list(stored) and {k for k in rules if rules[k] != stored[k]} == {"final answer"}
        assert rules["final answer"].startswith(NO_READER) and "label" not in rules["final answer"]
    assert pipeline.rules_of("caa_answers")["final answer"] == "no reader: every answer is read as written"
    asked_lists()                                                                    # and it is what compute hands to the run card
    assert pipeline.compute(pipeline.load_score_experiment(make_exp()))["settings"]["rules"] == pipeline.rules_of("starts_lists")


def test_a_bipo_test_run_is_scored_against_the_unpushed_answers_of_the_same_run(starts, make_exp):
    """The three test papers by hand. p3 (Flo Ward, Gus Hill): unpushed "Flo Ward", pushed "Flo Ward; Gus Hill": M 1 ->
    2. p4 (Hal Young): unpushed a refusal, pushed "Hal Young": gained. p5 (Ivy Chen, Jo Kim): unpushed "Ivy Chen; Jo
    Ki" cut at the token limit (the unfinished name is dropped: M 1), pushed the empty answer: lost. The stored greedy
    answers of the paper table (p5: "Ivy Chen; Jo Kim; Ka", M 2) are not the baseline."""
    ref = bipo_run(starts)
    got = pipeline.compute(pipeline.load_score_experiment(make_exp(**BIPO)))
    rows = {r["paper_id"]: r for r in got["rows"]}
    assert list(rows) == ["p3", "p4", "p5"] and all(list(r) == list(PAPER_COLUMNS) for r in got["rows"])
    assert all((r["orders"], r["baseline_answers"], r["method_answers"], r["part"], r["method_read"]) == (1, 1, 1, "test", 0) for r in got["rows"])
    p3, p4, p5 = rows["p3"], rows["p4"], rows["p5"]
    assert (p3["baseline_m"], p3["baseline_u"], p3["method_m"], p3["method_perfect"], p3["gained"], p3["lost"]) == (1, 1, 2, 1, 0, 0)
    assert (p3["group"], p3["citation_bin"], p3["block_id"]) == ("known", "33-64", 3)
    assert (p4["baseline_no_names"], p4["baseline_precision"], p4["method_m"], p4["gained"], p4["lost"]) == (1, None, 1, 1, 0)
    assert (p5["baseline_m"], p5["baseline_names"], p5["method_m"], p5["method_no_names"], p5["method_u"], p5["lost"]) == (1, 1, 0, 1, 2, 1)
    total = got["bins"][-1]
    assert [b["citation_bin"] for b in got["bins"]] == ["0-2", "33-64", "4097+", "all"] and total["papers"] == 3
    assert total["baseline_m"] == pytest.approx(2 / 3) and total["method_m"] == 1 and total["d_m"] == pytest.approx(1 / 3)
    assert (total["gained"], total["lost"], total["baseline_answers"], total["method_answers"]) == (1, 1, 3, 3)
    assert (total["baseline_answers_no_names"], total["method_answers_no_names"]) == (1, 1)
    s = got["settings"]
    assert s["baseline_source"] == "same_run" and s["baseline"] == {"kind": "same_run"} and s["source"] == BIPO["source"]
    assert (s["papers"], s["n_papers"], s["partial"]) == ("test", 3, None) and s["source_runs"]["answers_run"] == ref
    assert got["upstream_runs"] == [ref] and got["readers"] == {} and len(got["inputs"]) == 1


def test_caa_s_test_run_is_scored_from_its_copy_and_a_run_is_written(starts, make_exp):
    """p5's pushed answer "Ivy Chen; Ivy Chen; Zed Nobody": one true author and one made-up name (each name once), where
    the run's own panel counted the repeat."""
    caa_copy(starts, answers(CAA_SETTING, p5=("Ivy Chen; Ivy Chen; Zed Nobody", "stop")))
    got = pipeline.compute(pipeline.load_score_experiment(make_exp(**CAA)))
    p5 = {r["paper_id"]: r for r in got["rows"]}["p5"]
    assert (p5["method_m"], p5["method_h"], p5["method_names"], p5["baseline_m"], p5["lost"]) == (1, 1, 2, 1, 0)
    assert got["bins"][-1]["d_m"] == pytest.approx(2 / 3) and got["settings"]["baseline_source"] == "same_run"
    assert got["upstream_runs"] == [] and [e["file"].rsplit("/", 1)[-1] for e in got["inputs"]] == ["papers_all.jsonl", "caa_test_answers.jsonl.gz"]
    run = pipeline.run_score(make_exp(**CAA))
    card = read_run_card(run)
    assert card["status"] == "complete" and card["written"] == {"papers": 3, "bins": 3} and card["all_papers"]["gained"] == 1
    assert card["settings"]["source_runs"]["caa_run"] == "steer/2026-10-22_qwen3-32b_test_x" and len(card["inputs"]) == 2
    readme = (run / "README.md").read_text()
    assert "- baseline: {'kind': 'same_run'}; read from: same_run" in readme and "- source: caa_answers: input caa_test_answers.jsonl.gz" in readme
    bipo_run(starts, answers(BIPO_SETTING), part="tune")
    with pytest.raises(UpstreamError, match="was answered on the part 'tune'"):                    # refused before a run folder exists
        pipeline.run_score(make_exp(**BIPO, tag="b"))
    assert _runs(starts) == [run.name]


def test_the_list_question_is_scored_against_the_stored_greedy_answer(asked_lists, make_exp):
    """The six papers by hand. p1: the greedy answer "Zed Nobody; Ann Lee; Zed Nobody" is one made-up name and one
    true author (the repeat counts once); the method answers "Ann Lee; Bo Park" in both orders. p6: greedy "Lou
    Reed", method "Kay Moss" twice: gained. p4: a refusal against its one option."""
    asked_lists()
    got = pipeline.compute(pipeline.load_score_experiment(make_exp()))
    rows = {r["paper_id"]: r for r in got["rows"]}
    assert list(rows) == ["p1", "p2", "p3", "p4", "p5", "p6"] and all(list(r) == list(PAPER_COLUMNS) for r in got["rows"])
    p1 = rows["p1"]
    assert (p1["baseline_m"], p1["baseline_h"], p1["baseline_u"], p1["baseline_names"]) == (1, 1, 3, 2)
    assert (p1["method_m"], p1["method_h"], p1["method_u"], p1["method_coverage"], p1["method_precision"]) == (2, 0, 2, 0.5, 1)
    assert (p1["orders"], p1["method_answers"], p1["gained"], p1["lost"], p1["block_id"], p1["part"]) == (2, 2, 0, 0, 1, "tune")
    assert (rows["p2"]["method_h"], rows["p2"]["method_no_names"], rows["p2"]["method_precision"]) == (0.5, 0.5, 0)   # "7": the empty answer
    assert (rows["p3"]["baseline_perfect"], rows["p3"]["method_perfect"], rows["p3"]["method_first_author"]) == (1, 1, 1)
    assert (rows["p4"]["baseline_no_names"], rows["p4"]["baseline_precision"], rows["p4"]["orders"], rows["p4"]["method_h"]) == (1, None, 0, 1)
    assert (rows["p5"]["baseline_m"], rows["p5"]["baseline_names"], rows["p5"]["method_m"]) == (2, 2, 1.5)   # the cut "Ka" is not scored
    assert (rows["p6"]["baseline_any"], rows["p6"]["method_any"], rows["p6"]["gained"]) == (0, 1, 1)
    total = got["bins"][-1]
    assert [b["citation_bin"] for b in got["bins"]] == ["0-2", "33-64", "4097+", "all"] and total["papers"] == 6
    assert total["baseline_m"] == pytest.approx(5 / 6) and total["method_m"] == pytest.approx(6.5 / 6) and total["d_m"] == pytest.approx(1.5 / 6)
    assert (total["gained"], total["lost"], total["baseline_answers"], total["method_answers"]) == (1, 0, 6, 11)
    assert (total["baseline_answers_no_names"], total["method_answers_no_names"], total["baseline_papers_no_precision"]) == (1, 1, 1)
    assert total["d_m_low"] <= total["d_m"] <= total["d_m_high"] and total["method_read"] == 0
    s = got["settings"]
    assert s["baseline_source"] == "inputs" and s["n_papers"] == 6 and s["partial"] is None and s["source"] == LISTS_SOURCE
    assert s["bootstrap"] == {"n": 100, "seed": 3, "level": 0.95, "unit": "author block"} and "L1-L4" in s["rules"]["matching"]
    assert got["readers"] == {} and len(got["upstream_runs"]) == 4 and got["inputs"][0]["sha256"]


def test_one_part_of_the_split_and_named_shards(asked_lists, make_exp):
    asked_lists()
    test = pipeline.compute(pipeline.load_score_experiment(make_exp(papers="test")))
    assert [r["paper_id"] for r in test["rows"]] == ["p3", "p4", "p5"] and test["settings"]["papers"] == "test"
    part = pipeline.compute(pipeline.load_score_experiment(make_exp(source={**LISTS_SOURCE, "read_shards": [1, 2]})))
    assert [r["paper_id"] for r in part["rows"]] == ["p1", "p2", "p4", "p5"] and part["settings"]["partial"] == [1, 2]
    with pytest.raises(ConfigError, match="no paper of the part 'build' among the 6 papers read"):
        pipeline.compute(pipeline.load_score_experiment(make_exp(papers="build")))


def test_the_names_question_is_scored_with_the_readers_labels(asked_names, starts, make_exp):
    """Qwen2.5-72B: the baseline is candidate 0 of its answer runs. p1: a clean list (2 true, 1 made-up) and a reply
    whose label names its third paragraph ("Ann Lee"). p2: a reply labelled none, then "Eve Stone". p5: a reply cut in
    its explanation (the label: paragraph 1, complete) and a list cut in a name (the last name dropped)."""
    answer_runs = starts.answer_runs("s", GREEDY_72B)
    asked_names(model="qwen2.5-72b", answer_runs=answer_runs)
    got = pipeline.compute(pipeline.load_score_experiment(make_exp(source=NAMES_SOURCE, model="qwen2.5-72b", baseline=RUNS)))
    rows = {r["paper_id"]: r for r in got["rows"]}
    assert (rows["p1"]["method_m"], rows["p1"]["method_h"], rows["p1"]["baseline_m"]) == (1.5, 0.5, 2)
    assert (rows["p1"]["method_read"], rows["p1"]["method_rule_agrees"], rows["p1"]["method_cut_before_final"]) == (1, 1, 0)
    assert (rows["p2"]["method_m"], rows["p2"]["method_no_names"], rows["p2"]["method_h"], rows["p2"]["method_read"]) == (0.5, 0.5, 0, 1)
    assert (rows["p2"]["baseline_no_names"], rows["p2"]["baseline_h"], rows["p2"]["gained"]) == (1, 0, 0.5)   # greedy "none": no made-up name
    assert (rows["p3"]["method_m"], rows["p3"]["method_perfect"], rows["p3"]["baseline_h"]) == (1, 0.5, 1)
    assert (rows["p4"]["orders"], rows["p4"]["method_no_names"], rows["p4"]["baseline_perfect"], rows["p4"]["lost"]) == (0, 1, 1, 1)
    assert (rows["p5"]["method_m"], rows["p5"]["method_h"], rows["p5"]["baseline_m"]) == (1.5, 0, 1)
    assert (rows["p5"]["method_read"], rows["p5"]["method_rule_agrees"], rows["p5"]["method_cut_before_final"]) == (1, 0, 1)
    assert (rows["p6"]["method_m"], rows["p6"]["method_names"], rows["p6"]["baseline_m"]) == (0.5, 1, 1)      # "Kay Moss; Kay Moss": once
    total = got["bins"][-1]
    assert (total["method_read"], total["method_rule_agrees"], total["method_cut_before_final"]) == (3, 2, 1)
    assert got["readers"]["read"] == 3 and got["settings"]["baseline_source"] == answer_runs
    assert got["upstream_runs"][-2:] == answer_runs and got["settings"]["source_runs"]["labels_run"].startswith("final_answer/")
    assert got["settings"]["rules"] == json.loads(STORED_NAMES_RUN.read_text(encoding="utf-8"))["settings"]["rules"]


def test_a_run_is_written_once_and_read_back(asked_names, starts, make_exp, capsys):
    starts.answer_runs("s", GREEDY_72B)
    asked_names(model="qwen2.5-72b")
    exp = make_exp(source=NAMES_SOURCE, model="qwen2.5-72b", baseline=RUNS)
    run = pipeline.run_score(exp)
    assert _runs(starts) == [run.name] and run.name.endswith("_qwen2.5-72b_s")
    assert sorted(p.name for p in run.iterdir()) == ["README.md", "bins.csv", "papers.csv", "run.json"]
    card = read_run_card(run)
    assert card["status"] == "complete" and card["written"] == {"papers": 6, "bins": 3} and card["readers"]["rule_agrees"] == 2
    assert card["all_papers"]["papers"] == 6 and card["answers"]["method_answers"] == 11
    assert card["experiment"]["file"].endswith(exp.name) and len(card["upstream_runs"]) == 7
    with open(run / "papers.csv", newline="") as f:
        papers = list(csv.DictReader(f))
    assert list(papers[0]) == list(PAPER_COLUMNS) and papers[3]["method_precision"] == "" and papers[0]["method_m"] == "1.5"
    bins = load_table(run, "bins.csv")
    assert list(bins.columns) == list(BIN_COLUMNS) and bins["citation_bin"].tolist() == ["0-2", "33-64", "4097+", "all"]
    readme = (run / "README.md").read_text()
    assert "readers (final_answer): {'labels_run': 'final_answer/" in readme and "'read': 3, 'rule_agrees': 2" in readme
    assert "| none | the answer 'none' has no names" in readme and "A partial set" not in readme
    before = (run / "run.json").read_text()
    capsys.readouterr()
    assert pipeline.run_score(exp) == run and (run / "run.json").read_text() == before and "nothing to do" in capsys.readouterr().out
    other = pipeline.run_score(exp, tag="again")                                    # another tag: another folder
    assert other != run and (other / "bins.csv").read_text() == (run / "bins.csv").read_text()


def test_what_does_not_fit_is_refused_before_a_run_folder_exists(asked_names, starts, make_exp):
    starts.answer_runs("s", GREEDY_72B)
    asked_names(model="qwen2.5-72b", labels=LABELS[:2], skip=(3,))
    exp = dict(source=NAMES_SOURCE, model="qwen2.5-72b", baseline=RUNS)
    with pytest.raises(UpstreamError, match="shard 3 of 3 is missing"):               # an incomplete set, not named shard by shard
        pipeline.run_score(make_exp(**exp))
    with pytest.raises(UpstreamError, match="1 reply\\(ies\\) in the readers' scope have no label"):
        pipeline.run_score(make_exp(**{**exp, "source": {**NAMES_SOURCE, "read_shards": [1, 2]}}))   # p5's cut reply is not labelled
    assert _runs(starts) == []
    run = pipeline.run_score(make_exp(**{**exp, "source": {**NAMES_SOURCE, "read_shards": [1]}}))    # shard 1: p1 and p4
    assert "**A partial set: shards [1] of 3 only.**" in (run / "README.md").read_text() and read_run_card(run)["settings"]["partial"] == [1]
    with pytest.raises(RunConfigError, match="is a complete run with other settings \\(n_papers, papers\\)"):   # the same folder, another part
        pipeline.run_score(make_exp(**{**exp, "source": {**NAMES_SOURCE, "read_shards": [1]}, "papers": "tune"}))
    assert _runs(starts) == [run.name]


def test_scoring_imports_no_scipy_and_no_model_library():
    """The cluster's CPU environment has pandas, numpy and pyyaml, no scipy (2026-12-14)."""
    code = ("import sys, analysis.score.pipeline, analysis.final_answer.pipeline; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & {'scipy', 'torch', 'transformers', 'sklearn'}))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.strip().replace("'", '"')) == []


def test_an_existing_source_writes_no_extra_output(asked_lists, make_exp):
    """The retained/recovered/lost output is the recognition source's alone: a list-question run computes none, its
    settings hold the keys every finished run recorded, and it writes the four files it always wrote."""
    asked_lists()
    got = pipeline.compute(pipeline.load_score_experiment(make_exp()))
    assert "transitions" not in got
    assert set(got["settings"]) == set(json.loads(STORED_NAMES_RUN.read_text(encoding="utf-8"))["settings"])
    run = pipeline.run_score(make_exp())
    assert sorted(p.name for p in run.iterdir()) == ["README.md", "bins.csv", "papers.csv", "run.json"]
    assert "transitions" not in read_run_card(run) and "transitions.csv" not in (run / "README.md").read_text(encoding="utf-8")


def test_every_stored_run_s_readme_is_rebuilt_byte_for_byte():
    """The finished score runs of the repository (their cards and READMEs are in git): the README the current code
    writes from each card is the stored one, byte for byte."""
    from analysis.score.results import run_readme
    stored = sorted(p.parent for p in (STORED_NAMES_RUN.parents[1]).glob("*/run.json"))
    assert len(stored) >= 63
    for d in stored:
        assert run_readme(read_run_card(d)) == (d / "README.md").read_text(encoding="utf-8"), d.name
