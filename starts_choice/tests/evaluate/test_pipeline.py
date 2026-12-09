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
from starts_choice.evaluate.endpoints import matched, once, panel_of
from starts_choice.evaluate.pipeline import load_experiment, run_evaluate
from starts_choice.evaluate.reading import order_choice
from starts_choice.evaluate.results import BIN_COLUMNS, PAPER_COLUMNS, SUMMARY_COLUMNS, load_table
from starts_choice.lists.results import load_options

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/
GOLD = {"p1": ["Ann Lee", "Bo Park", "Cy Diaz", "Di Evans"], "p2": ["Eve Stone"], "p3": ["Flo Ward", "Gus Hill"],
        "p4": ["Hal Young"], "p5": ["Ivy Chen", "Jo Kim"], "p6": ["Kay Moss"]}


def table(run, name):
    return list(csv.DictReader(open(run / name, encoding="utf-8")))


OTHER = "qwen2.5-72b"                       # a model whose greedy answer the input files do not store
# candidate 0 of each paper in OTHER's hand-written answer runs (conftest.write_answer_runs): its greedy answer and
# finish reason. Each differs from the stored (Qwen3-32B) greedy answer of tests/conftest.PAPERS, so the scores show
# which one was read.
OTHER_GREEDY = {"p1": ("Ann Lee; Bo Park; Cy Diaz", "stop"), "p2": ("Eve Stone", "stop"), "p3": ("Ned Stray", "stop"),
                "p4": ("Hal Young", "stop"), "p5": ("Ivy Chen; Ivy Chen", "stop"),
                "p6": ("Kay Moss; Lou Reed; Pat", "length")}          # cut: the scores drop its last name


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


def _greedy_columns(r: dict, text: str, finish: str) -> None:
    """The greedy_* and once_* columns of a papers.csv row are the panels of this greedy answer."""
    greedy = panel_of(matched(GOLD[r["paper_id"]], text, finish))
    once_ = panel_of(matched(GOLD[r["paper_id"]], once(text, finish), "stop"))
    for x in greedy:
        assert float(r[f"greedy_{x}"]) == pytest.approx(greedy[x]) and float(r[f"once_{x}"]) == pytest.approx(once_[x]), (r["paper_id"], x)
        assert float(r[f"d_{x}"]) == pytest.approx(float(r[f"method_{x}"]) - greedy[x])


def test_the_inputs_model_is_compared_with_the_stored_greedy_answer(chosen, evaluate_exp, input_rows):
    """Qwen3-32B (answer.model_profile.INPUTS_MODEL): the greedy answer is the input files' stored one, as before
    2026-12-09; the answer runs are not read (they hold the ordinary pool here, which the other path refuses), the
    source is recorded as inputs, and a run card written before greedy_source existed is the same run."""
    chosen()
    run = run_evaluate(evaluate_exp())
    stored = {r["paper_id"]: (r["greedy_text"], r["greedy_finish"]) for r in input_rows()}
    for r in table(run, "papers.csv"):
        _greedy_columns(r, *stored[r["paper_id"]])
    card = read_run_card(run)
    assert card["settings"]["greedy_source"] == "inputs" and not [u for u in card["upstream_runs"] if u.startswith("answer/")]
    assert "input files' stored greedy answer" in (run / "README.md").read_text()
    old = json.loads((run / "run.json").read_text())
    del old["settings"]["greedy_source"]                                                   # a card of 2026-12-01
    (run / "run.json").write_text(json.dumps(old))
    assert run_evaluate(evaluate_exp()) == run                                             # complete: nothing to do


def test_another_model_is_compared_with_its_own_greedy_answer(chosen_other, evaluate_exp):
    """Qwen2.5-72B: the greedy answer is candidate 0 of its own answer runs, not the stored Qwen3-32B answer. p1: the
    stored answer "Zed Nobody; Ann Lee" names 1 true author and 1 made-up name; candidate 0 "Ann Lee; Bo Park; Cy
    Diaz" names 3 and none, and greedy_m is 3. p6: candidate 0 was cut at the token limit, so its last name is dropped
    (2 names, as its finish reason says)."""
    answers, lists_run, choose_runs = chosen_other(OTHER, OTHER_GREEDY)
    run = run_evaluate(evaluate_exp(model=OTHER))
    assert run.name.endswith(f"_{OTHER}_e")
    papers = {r["paper_id"]: r for r in table(run, "papers.csv")}
    for pid, r in papers.items():
        _greedy_columns(r, *OTHER_GREEDY[pid])
    assert (papers["p1"]["greedy_m"], papers["p1"]["greedy_h"]) == ("3", "0")             # stored answer: 1 and 1
    assert papers["p3"]["greedy_m"] == "0" and papers["p4"]["greedy_m"] == "1"           # stored: 2 (both true), 0 (a refusal)
    assert (papers["p6"]["greedy_names"], papers["p6"]["greedy_m"], papers["p6"]["greedy_h"]) == ("2", "1", "1")
    assert (papers["p5"]["greedy_names"], papers["p5"]["once_names"]) == ("2", "1")       # "Ivy Chen; Ivy Chen"
    card = read_run_card(run)
    refs = [f"answer/{d.name}" for d in answers]
    assert card["settings"]["greedy_source"] == refs and set(refs) <= set(card["upstream_runs"])
    assert card["settings"]["lists_run"] == f"lists/{lists_run.name}"
    assert "candidate 0 of the model's own starts answer runs" in (run / "README.md").read_text()


def test_answer_runs_that_do_not_give_the_greedy_answer_are_refused(chosen_other, evaluate_exp, copy_root):
    """A candidate 0 whose forced start is not the most likely token (rank 2) is not the greedy answer: refused, and
    so are answer runs of other input files; nothing is written."""
    answers, _, _ = chosen_other(OTHER, OTHER_GREEDY, ranks={"p3": 2})
    with pytest.raises(UpstreamError, match="1 paper\\(s\\) whose candidate 0 has a start of rank other than 1.*p3, rank 2"):
        run_evaluate(evaluate_exp(model=OTHER))
    assert not list((copy_root / "data" / "runs").glob("evaluate/*"))
    for d in answers:                                       # every candidate 0 of rank 1 again, the runs of another input file
        rows = [json.loads(line) for line in (d / "candidates.jsonl").read_text().splitlines()]
        rows = [{**r, "start": {**r["start"], "rank": 1}} if r["candidate"] == 0 else r for r in rows]
        (d / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        card = json.loads((d / "run.json").read_text())
        card["settings"]["papers_sha256"] = ["0" * 64]
        (d / "run.json").write_text(json.dumps(card))
    with pytest.raises(UpstreamError, match="the answer runs read input files with the sha256 \\['00000000'\\]"):
        run_evaluate(evaluate_exp(model=OTHER))
    assert not list((copy_root / "data" / "runs").glob("evaluate/*"))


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
    for f in sorted((FOLDER / "config" / "experiments").glob("evaluate_*.yaml")):          # every evaluate file loads
        assert load_experiment(f.name)["step"] == "evaluate"
    exp = load_experiment("evaluate_starts_all_v3.yaml")
    assert (exp["lists_tag"], exp["choose_tag"], exp["shards"], exp["bootstrap_n"], exp["bootstrap_level"]) == \
        ("starts-all-v3", "starts-all-v3", 24, 2000, 0.95)
    assert json.dumps(exp["papers"]) == json.dumps(["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"])
