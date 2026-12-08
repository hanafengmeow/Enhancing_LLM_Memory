"""The people step end to end on the made-up papers: on a lists run written by hand (conftest.LISTED, no model) and on
one made by the lists step; the two files, the numbers, the run card, and what is refused."""

import json

import pytest

from shared_core.authorship.people import PEOPLE_RULE
from shared_core.common.config import ConfigError
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError, UpstreamError, is_finished, read_run_card

from starts_choice.people import pipeline
from starts_choice.people.pipeline import load_experiment, run_people
from starts_choice.people.results import OPTION_COLUMNS, PEOPLE_COLUMNS


def read(run, name):
    return list(iter_jsonl_resume(run / f"{name}.jsonl"))


def texts(run, paper):
    return [o["text"] for o in read(run, "options") if o["paper_id"] == paper]


def test_the_run_end_to_end_shows_every_person(lists_run, people_exp):
    """show all on the worked example: 13 people of 5 papers, each an option, in the order first written; p4 has no
    option in the lists run, so no person, and is counted."""
    lists = lists_run()
    run = run_people(people_exp())
    assert is_finished(run) and run.name.endswith("_qwen3-32b_n") and run.parent.name == "people"
    assert sorted(f.name for f in run.iterdir()) == ["README.md", "options.jsonl.gz", "people.jsonl.gz", "run.json"]
    options, people = read(run, "options"), read(run, "people")
    assert all(list(o) == list(OPTION_COLUMNS) for o in options) and all(list(p) == list(PEOPLE_COLUMNS) for p in people)
    assert len(options) == len(people) == 13
    assert [(o["option"], o["text"], o["names"], o["person"], o["candidates"], o["lists"]) for o in options if o["paper_id"] == "p1"] == [
        (1, "Ann Lee", ["Ann Lee"], 0, 3, [1, 3]), (2, "Bo Park", ["Bo Park"], 1, 2, [1]), (3, "Quin Wrong", ["Quin Wrong"], 2, 1, [2])]
    assert texts(run, "p2") == ["Len Bass", "Paul Clements", "Rick Kazman"]              # the first spelling, once
    assert texts(run, "p3") == ["A One", "B Two", "C Three", "D Four"]                   # first written, not by rank
    assert [(p["name"], p["rank"], p["option"]) for p in people if p["paper_id"] == "p3"] == [
        ("A One", 3, 1), ("B Two", 2, 2), ("C Three", 1, 3), ("D Four", 4, 4)]
    assert texts(run, "p4") == [] and not [p for p in people if p["paper_id"] == "p4"]
    assert [o["paper_id"] for o in options] == sorted(o["paper_id"] for o in options)   # in the papers' order
    card = read_run_card(run)
    s = card["settings"]
    assert {k: s[k] for k in ("model", "lists_tag", "lists_run", "show", "rank_by", "n_papers")} == {
        "model": "qwen3-32b", "lists_tag": "l", "lists_run": f"lists/{lists.name}", "show": "all", "rank_by": None, "n_papers": 6}
    assert s["people_rule"] == PEOPLE_RULE and "first spelling" in s["name_rule"] and "counted once" in s["count_rule"]
    assert card["lists_run_people"] == 13                                # the lists run's numbers: the same people here
    assert card["upstream_runs"] == [f"lists/{lists.name}"]
    assert card["inputs"] == read_run_card(lists)["inputs"] and len(card["inputs"]) == 1          # as the lists run records them
    assert card["inputs"][0]["file"].endswith("data/inputs/papers_tune.jsonl") and len(card["inputs"][0]["sha256"]) == 64
    assert card["written"] == {"papers": 6, "people": 13, "options": 13, "papers_with_options": 5, "papers_without_people": 1,
                               "papers_where_people_differ_from_lists": 0}
    assert card["options_per_paper"] == {"min": 0, "max": 4, "mean": round(13 / 6, 3),
                                         "papers_by_number": {"0": 1, "1": 1, "2": 1, "3": 2, "4": 1}}
    assert card["people_per_paper"] == {"min": 0, "max": 4, "mean": round(13 / 6, 3)}
    assert card["experiment"]["file"].endswith("people_n.yaml") and "gold" not in json.dumps(options + people)
    text = (run / "README.md").read_text()
    assert "status: complete" in text and all(f"`{c}`" in text for c in [*OPTION_COLUMNS, *PEOPLE_COLUMNS])


def test_show_k_shows_the_people_named_by_the_most_candidates(lists_run, people_exp):
    """show 2, rank_by candidates. p3: C Three (3 candidates), B Two (2); A One and D Four (1 each) are not shown.
    p1: Ann Lee (3), Bo Park (2). p5 and p6 have at most 2 people: all shown. Every person stays in people.jsonl."""
    lists_run()
    run = run_people(people_exp(show=2, rank_by="candidates"))
    assert texts(run, "p3") == ["C Three", "B Two"] and texts(run, "p1") == ["Ann Lee", "Bo Park"]
    assert texts(run, "p5") == ["Ivy Chen", "Jo Kim"] and texts(run, "p6") == ["Lou Reed"]
    assert [(p["name"], p["rank"], p["option"]) for p in read(run, "people") if p["paper_id"] == "p3"] == [
        ("A One", 3, None), ("B Two", 2, 2), ("C Three", 1, 1), ("D Four", 4, None)]
    card = read_run_card(run)
    assert (card["settings"]["show"], card["settings"]["rank_by"]) == (2, "candidates")
    assert card["written"] == {"papers": 6, "people": 13, "options": 9, "papers_with_options": 5, "papers_without_people": 1,
                               "papers_where_people_differ_from_lists": 0}
    assert card["options_per_paper"]["max"] == 2 and card["people_per_paper"]["max"] == 4
    three = run_people(people_exp("people_3.yaml", tag="k3", show=3, rank_by="candidates"))
    assert texts(three, "p3") == ["C Three", "B Two", "A One"]                   # the tie at 1 candidate: the one written first


def test_the_same_command_again_does_nothing_and_other_settings_are_refused(lists_run, people_exp):
    lists_run()
    run = run_people(people_exp())
    before = {f.name: f.read_bytes() for f in run.iterdir()}
    assert run_people(people_exp()) == run and {f.name: f.read_bytes() for f in run.iterdir()} == before
    with pytest.raises(RunConfigError, match="other settings \\(rank_by, show\\)"):
        run_people(people_exp("people_other.yaml", show=2, rank_by="candidates"))
    other = run_people(people_exp("people_other.yaml", show=2, rank_by="candidates"), tag="k2")     # a new tag: a new run
    assert other != run and other.name.endswith("_qwen3-32b_k2")
    assert {f.name: f.read_bytes() for f in run.iterdir()} == before


def test_a_run_folder_that_was_started_with_other_settings_is_refused(lists_run, people_exp):
    lists_run()
    run = run_people(people_exp())
    card = json.loads((run / "run.json").read_text())
    (run / "run.json").write_text(json.dumps({**card, "status": "started"}))
    with pytest.raises(RunConfigError, match="already holds a run with different settings"):
        run_people(people_exp(show=1, rank_by="candidates"))


def test_the_run_on_a_lists_run_of_the_lists_step(listed, people_exp):
    """The same step on a lists run the lists step wrote (the ``answered`` candidates, a fake judge). p1's candidates
    "Ann Lee; Bo Park", "A. Lee; B. Park", "Quin Wrong", "Ann Lee" are the lists 1 "Ann Lee, Bo Park" (candidates 0,
    1), 2 "Quin Wrong", 3 "Ann Lee": Ann Lee is named by 3 candidates and shown as the first spelling, not "A. Lee"."""
    lists = listed()
    run = run_people(people_exp())
    p1 = [o for o in read(run, "options") if o["paper_id"] == "p1"]
    assert [(o["option"], o["text"], o["candidates"], o["lists"]) for o in p1] == [
        (1, "Ann Lee", 3, [1, 3]), (2, "Bo Park", 2, [1]), (3, "Quin Wrong", 1, [2])]
    assert texts(run, "p2") == ["Max Other", "Eve Stone"]
    card, theirs = read_run_card(run), read_run_card(lists)
    assert card["inputs"] == theirs["inputs"] and card["upstream_runs"] == [f"lists/{lists.name}"]
    assert card["written"]["papers"] == 6 and card["written"]["options"] == card["written"]["people"] == len(read(run, "options"))
    top = run_people(people_exp("people_1.yaml", tag="k1", show=1, rank_by="candidates"))
    assert texts(top, "p1") == ["Ann Lee"] and texts(top, "p2") == ["Eve Stone"]         # Eve Stone: 3 of p2's 4 candidates


def test_a_lists_run_that_does_not_fit_is_refused(lists_run, people_exp, data_root, worked_lists):
    lists_run({**worked_lists, "p9": [(["Zed Nobody"], [0], [0])]}, tag="s")                # a paper the input files do not hold
    with pytest.raises(UpstreamError, match="0 complete runs tagged l"):                   # the run tagged s is another tag
        run_people(people_exp())
    with pytest.raises(UpstreamError, match="a run of 6 papers \\(1 of them not in the input files\\)"):
        run_people(people_exp(lists_tag="s"))
    lists = lists_run()
    card = json.loads((lists / "run.json").read_text())

    def with_card(**change):
        (lists / "run.json").write_text(json.dumps({**card, **change}))
    with_card(inputs=[{**card["inputs"][0], "sha256": "0" * 64}])
    with pytest.raises(UpstreamError, match="its input files have the sha256 \\['00000000'\\], the input files read here"):
        run_people(people_exp())
    with_card(inputs=[])
    with pytest.raises(UpstreamError, match="its input files have the sha256 \\[\\]"):
        run_people(people_exp())
    with_card(settings={**card["settings"], "n_papers": 5})
    with pytest.raises(UpstreamError, match="a run of 5 papers \\(0 of them not in the input files\\), the input files hold 6"):
        run_people(people_exp())
    with_card(status="started")
    with pytest.raises(UpstreamError, match="0 complete runs tagged l"):
        run_people(people_exp())
    with_card()
    second = lists_run(tag="l", date="2026-01-01")                                         # two complete runs of the tag
    with pytest.raises(UpstreamError, match="2 complete runs tagged l"):
        run_people(people_exp())
    assert second != lists
    assert not (data_root / "data" / "runs" / "people").exists()                           # nothing was written


@pytest.mark.parametrize("options, error, message", [
    ([(["Lou Reed."], [0], [0])], RunConfigError, "paper p6: option 1: its name 'Lou Reed.' is not on one line"),
    ([(["Lou  Reed"], [0], [0])], RunConfigError, "paper p6: option 1: its name 'Lou  Reed' is not on one line"),
    ([([""], [0], [0])], RunConfigError, "paper p6: option 1: its name is empty")])
def test_a_paper_that_fails_the_checks_stops_the_run_before_anything_is_written(lists_run, people_exp, data_root, worked_lists,
                                                                                 options, error, message):
    """A name that is not on one line as the lists run writes it, or an empty name: the run stops and writes no card
    and no row."""
    lists_run({**worked_lists, "p6": options})
    with pytest.raises(error, match=message):
        run_people(people_exp())
    assert [f.name for d in (data_root / "data" / "runs" / "people").iterdir() for f in d.iterdir()] == []


def test_rows_that_fail_the_checks_stop_the_run(lists_run, people_exp, data_root, monkeypatch):
    """A bug that gave two options of a paper the same text never reaches a file."""
    lists_run()
    real = pipeline.paper_rows

    def twice(people, show, rank_by):
        options, rows = real(people, show, rank_by)
        if len(options) > 1:
            options[1].update(text=options[0]["text"], names=options[0]["names"])
        return options, rows
    monkeypatch.setattr(pipeline, "paper_rows", twice)
    with pytest.raises(RunConfigError, match="paper p1: two options show the same text 'Ann Lee'"):
        run_people(people_exp())
    assert [f.name for d in (data_root / "data" / "runs" / "people").iterdir() for f in d.iterdir()] == []


def test_two_spellings_of_one_person_in_two_lists_are_one_option(lists_run, people_exp, worked_lists):
    """p6: "Ann Lee" in option 1 (candidates 0, 1) and "A. Lee" in option 2 (candidate 2, with Bo Park): one person,
    shown as the first spelling "Ann Lee", named by the candidates of both options. "A. Lee" is not shown."""
    lists_run({**worked_lists, "p6": [(["Ann Lee"], [0], [0, 1]), (["A. Lee", "Bo Park"], [0, 1], [2])]})
    run = run_people(people_exp())
    assert [(o["option"], o["text"], o["person"], o["candidates"], o["lists"]) for o in read(run, "options") if o["paper_id"] == "p6"] == [
        (1, "Ann Lee", 0, 3, [1, 2]), (2, "Bo Park", 1, 1, [2])]
    assert read_run_card(run)["written"]["papers_where_people_differ_from_lists"] == 0     # the lists run's people: 0 and 1


@pytest.mark.parametrize("options, mine, theirs", [
    # the lists run split what is one person here: "Lou Reed" under its numbers 0 and 1 (it numbered over other spellings)
    ([(["Lou Reed"], [0], [0]), (["Lou Reed", "Kay Moss"], [1, 2], [1])], ["Lou Reed", "Kay Moss"], 3),
    # the lists run joined what are two people here: "Peter Wurman" and "Adam Wurman" under its one number 0
    ([(["Peter Wurman"], [0], [0]), (["Adam Wurman"], [0], [1])], ["Peter Wurman", "Adam Wurman"], 1)])
def test_the_papers_whose_people_differ_from_the_lists_run_s_are_counted_not_refused(lists_run, people_exp, worked_lists,
                                                                                    options, mine, theirs):
    """The lists run numbered its people over every spelling of every kept candidate, this step over the shown names:
    where the two tell another number of people apart, the paper is written by this step's people and counted."""
    lists_run({**worked_lists, "p6": options})
    run = run_people(people_exp())
    assert texts(run, "p6") == mine
    card = read_run_card(run)
    assert card["written"]["papers_where_people_differ_from_lists"] == 1 and card["lists_run_people"] == 12 + theirs
    assert card["written"]["people"] == 12 + len(mine)
    assert "1 papers have another number of people here" in (run / "README.md").read_text()


@pytest.mark.parametrize("change, message", [
    ({"show": "all", "rank_by": "candidates"}, "show 'all' takes rank_by null"),
    ({"show": 3}, "show 3 needs rank_by 'candidates'"), ({"show": 3, "rank_by": "lists"}, "show 3 needs rank_by 'candidates'"),
    ({"rank_by": "lists"}, "show 'all' takes rank_by null"), ({"show": 0, "rank_by": "candidates"}, "at least 1"),
    ({"show": True, "rank_by": "candidates"}, "at least 1"), ({"show": "8", "rank_by": "candidates"}, "at least 1"),
    ({"show": None}, "at least 1"), ({"workers": 2}, "unknown keys"), ({"first_candidates": 8}, "unknown keys"),
    ({"step": "lists"}, "step"), ({"papers": []}, "papers"), ({"papers": "papers_tune.jsonl"}, "papers"),
    ({"papers": ["a.jsonl", "a.jsonl"]}, "papers"), ({"lists_tag": ""}, "lists_tag"), ({"tag": None}, "tag"),
    ({"description": ""}, "description"), ({"model": "gpt"}, "unknown model")])
def test_an_experiment_file_with_a_wrong_key_or_value_is_refused(people_exp, change, message):
    with pytest.raises(ConfigError, match=message):
        load_experiment(people_exp(**change))


@pytest.mark.parametrize("key", ["description", "step", "tag", "model", "papers", "lists_tag", "show", "rank_by"])
def test_every_key_is_required(people_exp, key):
    """Also rank_by: ``rank_by: null`` is written out, a file without the key is refused (no default in code)."""
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(people_exp(drop=(key,)))
    with pytest.raises(ConfigError, match="no experiment file"):
        load_experiment("people_missing.yaml")


def test_the_design_s_files_load():
    """The two experiment files: the people of the lists of the first 8 starts and of all 32, every person shown
    (the user, 2026-12-08). Only the tags differ."""
    eight, every = load_experiment("people_starts_first8_v3.yaml"), load_experiment("people_starts_all_v3.yaml")
    assert (eight["tag"], eight["lists_tag"]) == ("starts-first8-v3", "starts-first8-v3")
    assert (every["tag"], every["lists_tag"]) == ("starts-all-v3", "starts-all-v3")
    for exp in (eight, every):
        assert (exp["step"], exp["model"], exp["show"], exp["rank_by"]) == ("people", "qwen3-32b", "all", None)
        assert exp["papers"] == ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"]
    same = ("step", "model", "papers", "show", "rank_by")
    assert {k: eight[k] for k in same} == {k: every[k] for k in same}
    from starts_choice.lists.pipeline import load_experiment as lists_experiment
    for exp in (eight, every):                                     # the lists run each reads: its tag, model and papers
        lists = lists_experiment(f"lists_{exp['file'].name.removeprefix('people_')}")
        assert (lists["tag"], lists["model"], lists["papers"]) == (exp["lists_tag"], exp["model"], exp["papers"])
