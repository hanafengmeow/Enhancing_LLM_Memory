"""The evaluate step end to end on the made-up papers: the answer the tiny model chose in each order, scored against
the true authors, the tables, the run card, and what is refused."""

import csv
import json
from pathlib import Path

import pytest

from shared_core.common.config import ConfigError
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError, UpstreamError, is_finished, read_run_card

from starts_choice.evaluate import pipeline
from starts_choice.evaluate.endpoints import matched, panel_of
from starts_choice.evaluate.pipeline import load_experiment, run_evaluate
from starts_choice.evaluate.reading import order_choice
from starts_choice.evaluate.results import BIN_COLUMNS, PAPER_COLUMNS, SUMMARY_COLUMNS, load_table
from starts_choice.lists.results import load_options

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/
GOLD = {"p1": ["Ann Lee", "Bo Park", "Cy Diaz", "Di Evans"], "p2": ["Eve Stone"], "p3": ["Flo Ward", "Gus Hill"],
        "p4": ["Hal Young"], "p5": ["Ivy Chen", "Jo Kim"], "p6": ["Kay Moss"]}


def table(run, name):
    return list(csv.DictReader(open(run / name, encoding="utf-8")))


def test_the_run_end_to_end(chosen, evaluate_exp):
    """Every paper's row is the mean over its two orders of the option behind the number the tiny model wrote, scored
    by hand here from the choose runs and the lists run; the greedy columns are the stored greedy answer's."""
    lists_run, choose_runs = chosen()
    run = run_evaluate(evaluate_exp())
    assert is_finished(run) and run.name.endswith("_qwen3-32b_e")
    assert sorted(f.name for f in run.iterdir()) == ["README.md", "bins.csv", "papers.csv", "run.json", "summary.csv"]
    papers = table(run, "papers.csv")
    assert [r["paper_id"] for r in papers] == ["p1", "p2", "p3", "p4", "p5", "p6"] and list(papers[0]) == list(PAPER_COLUMNS)
    options = load_options(lists_run)["options"]
    questions = {}
    for d in choose_runs:
        for q in iter_jsonl_resume(d / "questions.jsonl"):
            questions.setdefault(q["paper_id"], []).append(q)
    for r in papers:
        pid = r["paper_id"]
        names = {o["option"]: "; ".join(o["names"]) for o in options[pid]}
        picks = [order_choice(q, "written") for q in questions[pid]]
        panels = [panel_of(matched(GOLD[pid], names[o] if o is not None else "", "stop")) for o in picks]
        assert r["options_written"] == " ".join("-" if o is None else str(o) for o in picks) and int(r["orders"]) == len(picks) == 2
        assert float(r["method_m"]) == pytest.approx(sum(p["m"] for p in panels) / 2)
        assert float(r["method_recall"]) == pytest.approx(sum(p["recall"] for p in panels) / 2)
        assert float(r["method_h"]) == pytest.approx(sum(p["h"] for p in panels) / 2)
        assert float(r["d_m"]) == pytest.approx(float(r["method_m"]) - float(r["greedy_m"]))
    by = {r["paper_id"]: r for r in papers}
    assert (by["p1"]["greedy_m"], by["p1"]["greedy_h"]) == ("1", "1") and by["p3"]["greedy_m"] == "2"      # "Zed Nobody; Ann Lee"; both true
    assert by["p4"]["greedy_m"] == "0" and by["p4"]["greedy_names"] == "0"                                  # a refusal: no name
    summary, bins = table(run, "summary.csv"), table(run, "bins.csv")
    assert list(summary[0]) == list(SUMMARY_COLUMNS) and list(bins[0]) == list(BIN_COLUMNS)
    whole = next(r for r in summary if (r["part"], r["group"], r["band"]) == ("all", "all", "all"))
    assert int(whole["papers"]) == 6 and float(whole["greedy_m"]) == pytest.approx(sum(float(r["greedy_m"]) for r in papers) / 6)
    assert float(whole["d_m"]) == pytest.approx(sum(float(r["d_m"]) for r in papers) / 6)
    assert float(whole["d_m_low"]) <= float(whole["d_m"]) <= float(whole["d_m_high"])
    assert {r["citation_bin"] for r in bins} == {"0-2", "33-64", "4097+"}
    card = read_run_card(run)
    s = card["settings"]
    assert s["lists_run"] == f"lists/{lists_run.name}" and s["choose_runs"] == [f"choose/{d.name}" for d in choose_runs]
    assert s["bootstrap"] == {"n": 100, "seed": 3, "level": 0.95, "unit": "author block"}
    assert card["written"] == {"papers": 6, "papers_asked": 6, "questions": 12}
    assert card["all_papers"]["papers"] == 6 and card["all_papers"]["d_m"] == pytest.approx(float(whole["d_m"]))
    assert load_table(run, "papers.csv")["paper_id"].tolist() == ["p1", "p2", "p3", "p4", "p5", "p6"]
    assert run_evaluate(evaluate_exp()) == run                                              # complete: nothing to do
    with pytest.raises(RunConfigError, match="different settings|other settings"):
        run_evaluate(evaluate_exp("evaluate_other.yaml", bootstrap_seed=4))


def test_several_workers_write_the_same_tables(chosen, evaluate_exp):
    chosen()
    one, two = run_evaluate(evaluate_exp()), run_evaluate(evaluate_exp("evaluate_w.yaml", tag="w", workers=2))
    for name in ("papers.csv", "summary.csv", "bins.csv"):
        assert (one / name).read_text() == (two / name).read_text()


def test_choose_runs_about_another_lists_run_are_refused(chosen, evaluate_exp, copy_root, monkeypatch):
    lists_run, choose_runs = chosen()
    real = pipeline.load_shards
    monkeypatch.setattr(pipeline, "load_shards", lambda *a: {**real(*a), "settings": {**real(*a)["settings"], "options_run": "lists/other"}})
    with pytest.raises(UpstreamError, match="the choose runs asked about lists/other, the lists run read here is lists/"):
        run_evaluate(evaluate_exp())

    def other_options(*a):
        got = real(*a)
        q = got["questions"]["p1"][0]
        return {**got, "questions": {**got["questions"], "p1": [{**q, "shown": [*q["shown"][:-1], 99]}, *got["questions"]["p1"][1:]]}}
    monkeypatch.setattr(pipeline, "load_shards", other_options)
    with pytest.raises(UpstreamError, match="paper p1, order 0: the question shows the options"):
        run_evaluate(evaluate_exp())
    assert not list((copy_root / "data" / "runs").glob("evaluate/*"))                       # nothing was started
    monkeypatch.setattr(pipeline, "load_shards", real)
    with pytest.raises(UpstreamError, match="shard 1 of 3 is missing"):
        run_evaluate(evaluate_exp(shards=3))


def test_a_paper_with_enough_options_and_no_question_is_refused(chosen, evaluate_exp, copy_root, monkeypatch):
    """A paper the choose runs should have asked (choose's MIN_ASKED options or more) and did not is refused, never
    scored as the empty answer, and before a run folder exists; a paper with fewer options has no question by design."""
    chosen()
    real = pipeline.load_shards
    monkeypatch.setattr(pipeline, "load_shards", lambda *a: {**real(*a), "questions": {k: v for k, v in real(*a)["questions"].items() if k != "p1"}})
    with pytest.raises(UpstreamError, match="1 paper\\(s\\) have 2 options or more and no question in the choose runs \\(the first: p1, 3 options\\)"):
        run_evaluate(evaluate_exp())
    assert not list((copy_root / "data" / "runs").glob("evaluate/*"))
    options = {"p1": [{"option": 1}, {"option": 2}], "p2": [{"option": 1}]}                 # p1 at the limit, p2 below it, p3 without an option
    choose = {"settings": {"papers_sha256": ["a"], "options_run": "lists/x"}, "questions": {}}
    with pytest.raises(UpstreamError, match="1 paper\\(s\\) have 2 options or more and no question in the choose runs \\(the first: p1, 2 options\\)"):
        pipeline.check_questions("lists/x", choose, options, ["a"], ["p1", "p2", "p3"])
    asked = {**choose, "questions": {"p1": [{"order": 0, "shown": [2, 1]}]}}
    pipeline.check_questions("lists/x", asked, options, ["a"], ["p1", "p2", "p3"])           # p2 and p3: nothing to ask, no refusal


def test_choose_runs_of_other_input_files_are_refused(chosen, evaluate_exp, copy_root):
    """Code review P2-1 (data.md: the same input sha256 or refuse): the papers file is changed after the choose runs
    read it (one greedy answer edited). Without the check the run finished, scoring against other rows."""
    chosen()
    f = copy_root / "data" / "inputs" / "papers_tune.jsonl"
    rows = [json.loads(line) for line in f.read_text().splitlines()]
    rows[0]["greedy_text"] = "Ann Lee; Bo Park; Cy Diaz; Di Evans"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(UpstreamError, match="the choose runs read input files with the sha256 .* the input files read here have"):
        run_evaluate(evaluate_exp())
    assert not list((copy_root / "data" / "runs").glob("evaluate/*"))


@pytest.mark.parametrize("change, message", [
    ({"selector": "vote"}, "unknown keys"), ({"step": "choose"}, "step"), ({"shards": 0}, "shards"), ({"bootstrap_n": 0}, "bootstrap_n"),
    ({"bootstrap_seed": 1.5}, "bootstrap_seed"), ({"bootstrap_level": 1}, "bootstrap_level"), ({"bootstrap_level": "x"}, "bootstrap_level"),
    ({"papers": []}, "papers"), ({"choose_tag": ""}, "choose_tag"), ({"workers": True}, "workers"), ({"model": "gpt"}, "unknown model")])
def test_an_experiment_file_with_a_wrong_key_or_value_is_refused(evaluate_exp, change, message):
    with pytest.raises(ConfigError, match=message):
        load_experiment(evaluate_exp(**change))


def test_a_missing_key_is_refused_and_the_design_s_file_loads(evaluate_exp):
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(evaluate_exp(drop=("shards",)))
    exp = load_experiment("evaluate_starts_all_v3.yaml")
    assert (exp["lists_tag"], exp["choose_tag"], exp["shards"], exp["bootstrap_n"], exp["bootstrap_level"]) == \
        ("starts-all-v3", "starts-all-v3", 24, 2000, 0.95)
    assert json.dumps(exp["papers"]) == json.dumps(["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"])
