"""pipeline.py with a recognition_select source (design 7.4): per paper the gold rows the greedy answer (G) and the
selection (S) match, retained = G & S, recovered = S - G, lost = G - S, the three identities held, the papers whose
true list holds a repeated string or two authors with one surname and first initial flagged and counted apart; the
baseline of each model; the one experiment file for every model and select run (--model, --select-run); the
transitions table a run writes."""

import csv
import json
import runpy
import sys

import pytest
import yaml
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError, read_run_card

from analysis.common.experiment import EXPERIMENTS_DIR
from analysis.score import pipeline
from analysis.score.answers import NO_READER
from analysis.score.results import TRANSITION_COLUMNS
from analysis.score.sources import recognition_select

from .conftest import GREEDY_72B, LISTS_SOURCE, POOL_72B, REF, REF_72B, SELECT_SOURCE, SELECTED, pool, predictions, regold

REPO = EXPERIMENTS_DIR.parents[2]
# Against the stored greedy answers: (G, S, retained, recovered, lost) as gold row indices.
EXPECTED = {"p1": ([0], [0, 1], [0], [1], []),          # greedy "Zed Nobody; Ann Lee; Zed Nobody"
            "p2": ([], [], [], [], []),                 # greedy "Max Other", nothing selected
            "p3": ([0, 1], [1], [1], [], [0]),          # greedy perfect; Flo Ward not selected: lost
            "p4": ([], [0], [], [0], []),               # greedy a refusal
            "p5": ([0, 1], [0], [0], [], [1]),          # greedy "Ivy Chen; Jo Kim; Ka" (cut: Ka dropped)
            "p6": ([], [0], [], [0], [])}               # greedy "Lou Reed"
SOURCE_72B = {**SELECT_SOURCE, "select_run": REF_72B}
RUNS_72B = {"kind": "answer_runs", "answer_tag": "s", "shards": 2}


def _rows(got):
    return {r["paper_id"]: r for r in got["transitions"]["rows"]}


def test_retained_recovered_and_lost_against_the_stored_greedy_answer(starts, select, make_exp):
    """Qwen3-32B: the baseline is the greedy answer the input files store (kind inputs). Per paper the sets by hand
    (EXPECTED) and the three identities; totals 3 retained, 3 recovered, 2 lost = baseline M 5, method M 6."""
    pool(starts)
    select()
    got = pipeline.compute(pipeline.load_score_experiment(make_exp(source=SELECT_SOURCE)))
    assert got["settings"]["baseline_source"] == "inputs" and got["settings"]["rules"]["final answer"] == NO_READER
    assert "overrides" not in got["settings"]
    rows, papers = _rows(got), {r["paper_id"]: r for r in got["rows"]}
    assert list(rows) == list(papers) and all(list(r) == list(TRANSITION_COLUMNS) for r in rows.values())
    for pid, (g, s, retained, recovered, lost) in EXPECTED.items():
        r = rows[pid]
        assert (r["retained"], r["recovered"], r["lost"]) == (retained, recovered, lost), pid
        assert (r["n_retained"], r["n_recovered"], r["n_lost"]) == (len(retained), len(recovered), len(lost))
        assert (r["baseline_m"], r["method_m"]) == (len(g), len(s)) == (papers[pid]["baseline_m"], papers[pid]["method_m"])
        assert r["n_retained"] + r["n_lost"] == r["baseline_m"] and r["n_retained"] + r["n_recovered"] == r["method_m"]
        assert r["n_recovered"] - r["n_lost"] == r["method_m"] - r["baseline_m"]
        assert (r["gold_repeated"], r["gold_same_initial"], r["part"]) == (False, False, papers[pid]["part"])
    counts = got["transitions"]["counts"]
    assert counts["all"] == counts["unflagged"] == {"papers": 6, "retained": 3, "recovered": 3, "lost": 2}
    assert counts["gold_repeated"] == counts["gold_same_initial"] == {"papers": 0, "retained": 0, "recovered": 0, "lost": 0}


def test_a_weak_surname_match_is_neither_kept_nor_recovered(starts, select, make_exp):
    """"Lee" alone matches Ann Lee only at L5 (the surname), which the panel counts as made-up: S holds Bo Park alone,
    and Ann Lee, matched by the greedy answer, is lost."""
    pool(starts)
    select(predictions({**SELECTED, "p1": [(3, "Lee"), (5, "Bo Park")]}))
    p1 = _rows(pipeline.compute(pipeline.load_score_experiment(make_exp(source=SELECT_SOURCE))))["p1"]
    assert (p1["retained"], p1["recovered"], p1["lost"], p1["baseline_m"], p1["method_m"]) == ([], [1], [0], 1, 1)


def test_repeated_gold_strings_and_one_surname_initial_are_flagged_and_counted_apart(starts, select, make_exp):
    """p1's gold list holds "Ann Lee" twice (indices 0 and 2; never collapsed); p3's holds Flo Ward and Fay Ward (both
    F. Ward). The indices are the scorer's assignment: only the identities are asserted on those papers."""
    regold(starts, p1=["Ann Lee", "Bo Park", "Ann Lee"], p3=["Flo Ward", "Fay Ward"])
    pool(starts)
    select(predictions({**SELECTED, "p3": [(1, "F. Ward")]}))
    got = pipeline.compute(pipeline.load_score_experiment(make_exp(source=SELECT_SOURCE)))
    rows = _rows(got)
    assert [(pid, r["gold_repeated"], r["gold_same_initial"]) for pid, r in rows.items() if r["gold_repeated"] or r["gold_same_initial"]] == [
        ("p1", True, False), ("p3", False, True)]
    for pid, n_gold in (("p1", 3), ("p3", 2)):
        r = rows[pid]
        assert r["n_retained"] + r["n_lost"] == r["baseline_m"] and r["n_retained"] + r["n_recovered"] == r["method_m"]
        sets = r["retained"] + r["recovered"] + r["lost"]
        assert len(sets) == len(set(sets)) and set(sets) <= set(range(n_gold))
    assert (rows["p1"]["baseline_m"], rows["p1"]["method_m"], rows["p3"]["baseline_m"], rows["p3"]["method_m"]) == (1, 2, 1, 1)

    def total(pids):
        return {"papers": len(pids), **{k: sum(rows[p][f"n_{k}"] for p in pids) for k in ("retained", "recovered", "lost")}}
    counts = got["transitions"]["counts"]
    assert counts["gold_repeated"] == total(["p1"]) and counts["gold_same_initial"] == total(["p3"])
    assert counts["unflagged"] == total(["p2", "p4", "p5", "p6"]) == {"papers": 4, "retained": 1, "recovered": 2, "lost": 1}
    assert counts["all"] == total(list(rows))


def test_another_model_is_scored_against_candidate_0_of_the_pool_s_answer_runs(starts, select, make_exp):
    runs = starts.answer_runs("s", GREEDY_72B)
    ref = pool(starts, model="qwen2.5-72b", answer_runs=runs)
    select(model="qwen2.5-72b", pool_run=ref, ref=REF_72B)
    with pytest.raises(ConfigError, match="its baseline kind is answer_runs"):
        pipeline.load_score_experiment(make_exp(model="qwen2.5-72b", source=SOURCE_72B))   # the input files store Qwen3-32B's answer only
    got = pipeline.compute(pipeline.load_score_experiment(make_exp(model="qwen2.5-72b", source=SOURCE_72B, baseline=RUNS_72B)))
    assert got["settings"]["baseline_source"] == runs and set(runs) <= set(got["upstream_runs"])
    p1 = _rows(got)["p1"]                                                    # greedy "Ann Lee; Bo Park", selected the same
    assert (p1["retained"], p1["recovered"], p1["lost"]) == ([0, 1], [], [])


def test_the_baseline_must_come_from_the_answer_runs_the_pool_was_made_from(starts, select, make_exp):
    starts.answer_runs("s", GREEDY_72B)
    ref = pool(starts, model="qwen2.5-72b", answer_runs=["answer/2026-12-08_qwen2.5-72b_other-s1of2"])
    assert ref == POOL_72B
    select(model="qwen2.5-72b", pool_run=ref, ref=REF_72B)
    exp = make_exp(model="qwen2.5-72b", source=SOURCE_72B, baseline=RUNS_72B)
    with pytest.raises(UpstreamError, match="the source's options were made from the answer runs"):
        pipeline.compute(pipeline.load_score_experiment(exp))


def test_more_than_one_answer_a_paper_or_a_broken_identity_is_refused(starts, select, make_exp, monkeypatch):
    pool(starts)
    select()
    exp = pipeline.load_score_experiment(make_exp(source=SELECT_SOURCE))
    real = recognition_select.load

    def two_orders(spec, model):
        got = real(spec, model)
        return {**got, "answers": {**got["answers"], "p1": got["answers"]["p1"] * 2}, "orders": {**got["orders"], "p1": 2}}
    monkeypatch.setattr(recognition_select, "load", two_orders)
    with pytest.raises(ValueError, match="p1.*one answer"):
        pipeline.compute(exp)
    monkeypatch.setattr(recognition_select, "load", real)
    monkeypatch.setattr(pipeline, "matched_gold_indices", lambda authors, text, finish: [])
    with pytest.raises(ValueError, match="paper p1"):                         # greedy M 1, no matched gold row
        pipeline.compute(exp)


def test_one_file_for_every_model_and_select_run(starts, select, make_exp):
    """The file names no select run and a baseline per model; --model and --select-run name them, the run's tag gets
    the select run's own tag and its settings record both. A file run without a select run, or a select run given to
    another kind of source, is refused before a run folder exists."""
    pool(starts)
    select()
    by_model = {"by_model": {"qwen3-32b": {"kind": "inputs"}, "qwen2.5-72b": RUNS_72B}}
    exp = make_exp(source={**SELECT_SOURCE, "select_run": None}, baseline=by_model)
    with pytest.raises(ConfigError, match="--select-run"):
        pipeline.run_score(exp)
    with pytest.raises(ConfigError, match="no select_run to replace"):
        pipeline.load_score_experiment(make_exp(source=LISTS_SOURCE), select_run=REF)
    with pytest.raises(ConfigError, match="names no baseline of qwen3-14b"):
        pipeline.load_score_experiment(exp, model="qwen3-14b")
    with pytest.raises(ConfigError):
        pipeline.load_score_experiment(exp, model="no-such-model")
    loaded = pipeline.load_score_experiment(exp, model="qwen2.5-72b", select_run=REF_72B)
    assert loaded["baseline"] == RUNS_72B and loaded["source"]["select_run"] == REF_72B
    assert loaded["overrides"] == {"model": "qwen2.5-72b", "select_run": REF_72B} and loaded["model"] == "qwen2.5-72b"
    assert "overrides" not in pipeline.load_score_experiment(exp)
    run = pipeline.run_score(exp, model="qwen3-32b", select_run=REF)
    assert run.name.endswith("_qwen3-32b_s-binary-k8-v1")
    s = read_run_card(run)["settings"]
    assert s["overrides"] == {"model": "qwen3-32b", "select_run": REF} and s["baseline"] == {"kind": "inputs"}
    assert s["source"]["select_run"] == REF and s["source_runs"]["select_run"] == REF


def test_the_run_writes_the_transitions_table_and_its_counts(starts, select, make_exp):
    pool(starts)
    select()
    run = pipeline.run_score(make_exp(source=SELECT_SOURCE))
    assert sorted(p.name for p in run.iterdir()) == ["README.md", "bins.csv", "papers.csv", "run.json", "transitions.csv"]
    card = read_run_card(run)
    assert card["transitions"]["all"] == {"papers": 6, "retained": 3, "recovered": 3, "lost": 2}
    assert set(card["transitions"]) == {"all", "gold_repeated", "gold_same_initial", "unflagged"}
    with open(run / "transitions.csv", newline="", encoding="utf-8") as f:
        rows = {r["paper_id"]: r for r in csv.DictReader(f)}
    assert list(rows["p1"]) == list(TRANSITION_COLUMNS)
    assert [json.loads(rows["p3"][k]) for k in ("retained", "recovered", "lost")] == [[1], [], [0]]
    readme = (run / "README.md").read_text(encoding="utf-8")
    assert "## `transitions.csv`" in readme and all(f"| `{k}` |" in readme for k in TRANSITION_COLUMNS)


def test_the_command_line_passes_the_model_and_the_select_run(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "run_score", lambda *a, **k: calls.append((a, k)))
    script = str(REPO / "analysis" / "scripts" / "score" / "run.py")
    for argv, model, select_run in ((["--exp", "x.yaml"], None, None),
                                    (["--exp", "x.yaml", "--model", "qwen3-14b", "--select-run", "select/r"], "qwen3-14b", "select/r")):
        monkeypatch.setattr(sys, "argv", [script, *argv])
        runpy.run_path(script, run_name="__main__")
        assert calls.pop() == (("x.yaml",), {"tag": None, "accept_code_change": None, "model": model, "select_run": select_run,
                                             "papers": None})
    monkeypatch.setattr(sys, "argv", [script, "--exp", "x.yaml", "--papers", "test"])
    runpy.run_path(script, run_name="__main__")
    assert calls.pop()[1]["papers"] == "test"
    for part in ("all", "dev"):                                             # one part of split v3 only
        monkeypatch.setattr(sys, "argv", [script, "--exp", "x.yaml", "--papers", part])
        with pytest.raises(SystemExit):
            runpy.run_path(script, run_name="__main__")
    assert calls == []


def test_the_part_scored_can_be_named_on_the_command_line(starts, select, make_exp):
    """--papers replaces the file's part, checked as the file's (a steering source's run holds the test part alone),
    recorded in the overrides and in the run's tag, so one file's runs of two parts never share a folder."""
    from steer_runs import CAA_SPEC
    pool(starts)
    select()
    exp = make_exp(source=SELECT_SOURCE)
    loaded = pipeline.load_score_experiment(exp, papers="test")
    assert loaded["papers"] == "test" and loaded["overrides"] == {"papers": "test"}
    for part in ("dev", "all-tune"):
        with pytest.raises(ConfigError, match="papers is one of"):
            pipeline.load_score_experiment(exp, papers=part)
    caa = make_exp(source={"kind": "caa_answers", **CAA_SPEC}, baseline={"kind": "same_run"}, papers="test")
    with pytest.raises(ConfigError, match="holds the test part alone"):
        pipeline.load_score_experiment(caa, papers="tune")
    test, tune = pipeline.run_score(exp, papers="test"), pipeline.run_score(exp, papers="tune")
    assert test.name.endswith("_qwen3-32b_s-binary-k8-v1-test") and tune.name.endswith("_qwen3-32b_s-binary-k8-v1-tune")
    rows = {p.name: [r["paper_id"] for r in csv.DictReader(open(p / "transitions.csv", newline="", encoding="utf-8"))] for p in (test, tune)}
    assert rows == {test.name: ["p3", "p4", "p5"], tune.name: ["p1", "p2", "p6"]}
    card = read_run_card(test)
    assert card["settings"]["overrides"] == {"papers": "test"} and card["settings"]["papers"] == "test"
    assert card["transitions"]["all"] == {"papers": 3, "retained": 2, "recovered": 1, "lost": 2}


def test_the_one_recognition_experiment_file_binds_the_design_pools_and_baselines():
    """score_recognition_v1.yaml: no select run; for each of the 7 models the 3 pools of design section 8 (each a
    complete people run of that model in starts_choice) and the baseline (Qwen3-32B's stored greedy answer; another
    model's answer runs, as many shards as are there); it loads for every model; the recognize step's pools agree
    when its experiment file is there."""
    files = sorted(EXPERIMENTS_DIR.glob("score_recognition_*.yaml"))
    assert [f.name for f in files] == ["score_recognition_v1.yaml"]
    raw = yaml.safe_load(files[0].read_text(encoding="utf-8"))
    pools, baselines = raw["source"]["pools"], raw["baseline"]["by_model"]
    assert raw["source"]["select_run"] is None and set(pools) == set(baselines)
    design = {"qwen3-32b": ("2026-12-09", "v3c"), "qwen2.5-72b": ("2026-12-09", "v3"),
              **{m: ("2026-12-16", "v3") for m in ("llama-3.1-8b", "llama-3.3-70b", "mistral-small-3.2-24b", "olmo-3.1-32b", "qwen3-14b")}}
    runs = REPO / "starts_choice" / "data" / "runs"
    for model, (date, version) in design.items():
        assert pools[model] == [f"people/{date}_{model}_starts-{part}-{version}" for part in ("first8", "first16", "all")]
        for ref in pools[model]:
            card = read_run_card(runs / ref)
            assert card["status"] == "complete" and card["settings"]["model"] == model
        b = baselines[model]
        if model == "qwen3-32b":
            assert b == {"kind": "inputs"}
        else:
            assert b["kind"] == "answer_runs" and b["answer_tag"] == "starts-all-v3"
            assert len(list((runs / "answer").glob(f"*_{model}_starts-all-v3-s*of{b['shards']}"))) == b["shards"]
        exp = pipeline.load_score_experiment(files[0], model=model)
        assert exp["baseline"] == b and exp["source"]["kind"] == "recognition_select"
    recognize = REPO / "starts_choice" / "config" / "experiments" / "recognize_binary_v1.yaml"
    if recognize.exists():
        bound = yaml.safe_load(recognize.read_text(encoding="utf-8"))["pools"]
        assert {m: sorted(v.values()) for m, v in bound.items()} == {m: sorted(v) for m, v in pools.items()}
