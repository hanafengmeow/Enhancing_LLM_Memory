"""sources/gen_select_lists.py: per order the author list behind the number the model wrote, read as the forced-starts
list question is read; a paper not asked answers with its one list; the lists are the names the question showed; the
run is scored end to end against the stored greedy answer; the 24 experiment files of gen-select's settings load."""

import re

import pytest
from gen_select_runs import LISTS, PAPER_TABLE
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from starts_runs import IDS

from analysis.common.experiment import EXPERIMENTS_DIR
from analysis.score import pipeline
from analysis.score.answers import Answer
from analysis.score.sources import SOURCES, gen_select_lists, gen_select_names

SPEC = {"folder": "gen_select", "choose_run": "choose/c", "paper_table": PAPER_TABLE}
# Two options a paper (the top 2 of its lists), two orders: order 0 shows list 0 at number 1, order 1 list 1 at number 1.
WRITTEN = {"p1": ["2", "1"],                  # list 1 twice: Ann Lee; Bo Park
           "p2": ["2", "7"],                  # list 1 (Eve Stone), then no number of the question: the empty answer
           "p3": ["1", "2"],                  # list 0, then number 2 of the rotated order: list 0 again
           "p5": ["2", "Answer: 1"],          # list 1 (Ivy Chen), then text that is not one number: the empty answer
           "p6": ["", " 1\n"]}                # an empty reply: the empty answer; then list 1 (Kay Moss)


def test_the_kind_is_registered_with_its_keys():
    assert SOURCES["gen_select_lists"] is gen_select_lists and SOURCES["gen_select_names"] is gen_select_names
    assert gen_select_lists.KEYS == ("folder", "choose_run", "paper_table") and gen_select_lists.QUESTION == "lists"
    gen_select_lists.check_section(SPEC, "x.yaml")
    for change in ({"choose_run": "group/c"}, {"folder": "analysis"}, {"paper_table": {"folder": "starts_choice"}}):
        with pytest.raises(ConfigError):
            gen_select_lists.check_section({**SPEC, **change}, "x.yaml")


def test_the_answer_of_an_order_is_the_list_behind_the_written_number(gensel):
    group = gensel.group("g")
    choose = gensel.choose("c", group, "lists", WRITTEN)
    got = gen_select_lists.load(SPEC, "qwen3-32b")
    assert got["answers"]["p1"] == [Answer("Ann Lee; Bo Park"), Answer("Ann Lee; Bo Park")]
    assert got["answers"]["p2"] == [Answer("Eve Stone"), Answer("")]          # the list "Eve Stone." as the question showed it
    assert got["answers"]["p3"] == [Answer("Flo Ward; Gus Hill"), Answer("Flo Ward; Gus Hill")]
    assert got["answers"]["p5"] == [Answer("Ivy Chen"), Answer("")] and got["answers"]["p6"] == [Answer(""), Answer("Kay Moss")]
    assert got["answers"]["p4"] == [Answer("Pat Guess")] and got["orders"]["p4"] == 0      # not asked: its one list
    assert got["orders"] == {"p1": 2, "p2": 2, "p3": 2, "p4": 0, "p5": 2, "p6": 2} and got["read_ids"] == IDS and list(got["answers"]) == IDS
    assert all(not a.read and a.finish_reason == "stop" for answers in got["answers"].values() for a in answers)
    s = got["settings"]
    assert s["replies"] == {"replies": 10, "numbers": 7, "no_number": 3} and list(s["replies"]) == list(gen_select_lists.REPLY_COUNTS)
    assert (s["choose_run"], s["group_run"], s["question"], s["papers_asked"], s["papers_not_asked"]) == (choose, group, "lists", 5, 1)
    assert got["upstream_runs"] == [choose, group] and got["answer_runs"] is None and got["readers"] == {} and got["partial"] is None
    assert got["kind"] == "gen_select_lists" and got["folder"] == "starts_choice" and len(got["papers"]) == 6


def test_a_paper_without_any_list_answers_with_nothing(gensel):
    lists = {**LISTS, "p4": []}
    gensel.choose("c", gensel.group("g", lists), "lists", WRITTEN, lists=lists)
    got = gen_select_lists.load(SPEC, "qwen3-32b")
    assert got["answers"]["p4"] == [Answer("")] and got["orders"]["p4"] == 0


def test_a_run_that_does_not_fit_is_refused(gensel):
    """A names run read as the list question, a duplicate order, and a paper with two lists and no row."""
    group = gensel.group("g")
    gensel.choose("n", group, "names", {pid: ["1", "none"] for pid in WRITTEN} | {"p4": ["1"]})
    with pytest.raises(UpstreamError, match="asks the question 'names', the lists question is read here"):
        gen_select_lists.load({**SPEC, "choose_run": "choose/n"}, "qwen3-32b")
    gensel.choose("twice", group, "lists", WRITTEN, rows=lambda rows: [*rows, rows[0]])
    with pytest.raises(UpstreamError, match="paper p1 has the orders \\[0, 0, 1\\]"):
        gen_select_lists.load({**SPEC, "choose_run": "choose/twice"}, "qwen3-32b")
    gensel.choose("c", group, "lists", {k: v for k, v in WRITTEN.items() if k != "p6"})
    with pytest.raises(UpstreamError, match="paper p6 has 2 options in group/g .* and no row in choose/c"):
        gen_select_lists.load(SPEC, "qwen3-32b")


def test_the_list_question_is_scored_against_the_stored_greedy_answer(gensel, make_exp):
    """The six papers by hand. p1: greedy "Zed Nobody; Ann Lee; Zed Nobody" (M 1, H 1), the method "Ann Lee; Bo Park"
    in both orders (M 2). p2: greedy "Max Other" (M 0); the method names Eve Stone in one of two orders: half a paper
    gained. p4: a refusal against its one list, a made-up name. p6: greedy "Lou Reed", the method nothing, then Kay
    Moss."""
    gensel.choose("c", gensel.group("g"), "lists", WRITTEN)
    got = pipeline.compute(pipeline.load_score_experiment(make_exp(source={"kind": "gen_select_lists", **SPEC})))
    rows = {r["paper_id"]: r for r in got["rows"]}
    assert list(rows) == IDS
    assert (rows["p1"]["baseline_m"], rows["p1"]["baseline_h"], rows["p1"]["method_m"], rows["p1"]["method_h"], rows["p1"]["orders"]) == (1, 1, 2, 0, 2)
    assert (rows["p2"]["baseline_any"], rows["p2"]["method_any"], rows["p2"]["gained"], rows["p2"]["method_no_names"]) == (0, 0.5, 0.5, 0.5)
    assert (rows["p4"]["orders"], rows["p4"]["method_answers"], rows["p4"]["method_h"], rows["p4"]["baseline_no_names"]) == (0, 1, 1, 1)
    assert (rows["p5"]["baseline_m"], rows["p5"]["method_m"], rows["p5"]["lost"]) == (2, 0.5, 0.5)
    assert (rows["p6"]["baseline_h"], rows["p6"]["method_m"], rows["p6"]["gained"]) == (1, 0.5, 0.5)
    total = got["bins"][-1]
    assert (total["papers"], total["baseline_answers"], total["method_answers"], total["method_answers_no_names"]) == (6, 6, 11, 3)
    assert total["method_m"] == pytest.approx((2 + 0.5 + 2 + 0 + 0.5 + 0.5) / 6) and total["baseline_m"] == pytest.approx(5 / 6)
    s = got["settings"]
    assert s["baseline_source"] == "inputs" and s["partial"] is None and s["source_runs"]["replies"]["no_number"] == 3
    assert got["upstream_runs"] == ["choose/c", "group/g"] and [e["file"].rsplit("/", 1)[1] for e in got["inputs"]] == ["papers_all.jsonl", "papers_9108.csv"]


def test_the_24_experiment_files_of_gen_select_load():
    """One file a setting: 4 temperatures x (2 list questions + 4 names questions), each naming its own choose run (never
    a -frac10 run), its own tag, the paper table and the stored greedy answer as the baseline."""
    files = sorted(EXPERIMENTS_DIR.glob("score_gensel_*.yaml"))
    exps = [pipeline.load_score_experiment(f) for f in files]
    assert len(exps) == 24 and len({e["tag"] for e in exps}) == 24 and len({e["source"]["choose_run"] for e in exps}) == 24
    settings = set()
    for f, e in zip(files, exps):
        question, t, rule, k = re.fullmatch(r"score_gensel_(lists|names)_(t\d\d)_([a-z]+)(\d+)\.yaml", f.name).groups()
        settings.add((question, t, rule, k))
        assert e["source"] == {"kind": f"gen_select_{question}", "folder": "gen_select",
                               "choose_run": f"choose/2026-11-12_qwen3-32b_{t}-nocut-n100-{question}-{rule}{k}",
                               "paper_table": {"folder": "starts_choice", "inputs": ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"]}}
        assert e["tag"] == f"gensel-{t}-{question}-{rule}{k}" and e["model"] == "qwen3-32b" and e["baseline"] == {"kind": "inputs"}
        assert (e["papers"], e["bootstrap_n"], e["bootstrap_level"], e["seed"]) == ("all", 2000, 0.95, 42)
    assert settings == {(q, t, rule, k) for t in ("t07", "t10", "t13", "t16") for q, rule, k in (
        ("lists", "totalprob", "20"), ("lists", "totalprob", "30"), ("names", "count", "30"), ("names", "count", "50"),
        ("names", "totalprob", "30"), ("names", "totalprob", "50"))}
