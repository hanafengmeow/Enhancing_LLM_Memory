"""The people step end to end on the made-up papers: on a lists run written by hand (conftest.LISTED, no model) and on
one made by the lists step; the two files, the numbers, the run card, and what is refused. Every distinct spelling is
an option, nothing merged (the user, 2026-12-09)."""

import json

import pytest

from shared_core.authorship.people import PEOPLE_RULE
from shared_core.common.config import ConfigError
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError, UpstreamError, is_finished, read_run_card

from starts_choice.people import pipeline
from starts_choice.people.pipeline import load_experiment, run_people
from starts_choice.people.results import OPTION_COLUMNS, SPELLING_COLUMNS

EXCLUDE = ["one_token_name", "initials_only_name", "no_letter_name", "comma_in_name", "and_word", "digit", "symbol",
           "non_latin", "invisible_removed"]          # conftest.EXCLUDE: what the hand-written lists run records


def read(run, name):
    return list(iter_jsonl_resume(run / f"{name}.jsonl"))


def texts(run, paper):
    return [o["text"] for o in read(run, "options") if o["paper_id"] == paper]


def test_the_run_end_to_end_shows_every_spelling(lists_run, people_exp):
    """show all on the worked example: 15 spellings of 5 papers, each an option, in the order first written; p2's three
    spellings of one person are three options with one recorded person (13 people in all); p4 has no option in the
    lists run, so no spelling, and is counted."""
    lists = lists_run()
    run = run_people(people_exp())
    assert is_finished(run) and run.name.endswith("_qwen3-32b_n") and run.parent.name == "people"
    assert sorted(f.name for f in run.iterdir()) == ["README.md", "options.jsonl.gz", "run.json", "spellings.jsonl.gz"]
    options, spellings = read(run, "options"), read(run, "spellings")
    assert all(list(o) == list(OPTION_COLUMNS) for o in options) and all(list(r) == list(SPELLING_COLUMNS) for r in spellings)
    assert len(options) == len(spellings) == 15
    assert [(o["option"], o["text"], o["names"], o["spelling"], o["person"], o["candidates"], o["lists"])
            for o in options if o["paper_id"] == "p1"] == [
        (1, "Ann Lee", ["Ann Lee"], 0, 0, 3, [1, 3]), (2, "Bo Park", ["Bo Park"], 1, 1, 2, [1]),
        (3, "Quin Wrong", ["Quin Wrong"], 2, 2, 1, [2])]
    assert texts(run, "p2") == ["Len Bass", "Paul Clements", "L. Bass", "Rick Kazman", "Leonard Bass"]   # nothing merged
    assert [o["person"] for o in options if o["paper_id"] == "p2"] == [0, 1, 0, 2, 0]                  # recorded only
    assert texts(run, "p3") == ["A One", "B Two", "C Three", "D Four"]                   # first written, not by rank
    assert [(r["name"], r["rank"], r["option"]) for r in spellings if r["paper_id"] == "p3"] == [
        ("A One", 3, 1), ("B Two", 2, 2), ("C Three", 1, 3), ("D Four", 4, 4)]
    assert texts(run, "p4") == [] and not [r for r in spellings if r["paper_id"] == "p4"]
    assert [o["paper_id"] for o in options] == sorted(o["paper_id"] for o in options)   # in the papers' order
    card = read_run_card(run)
    s = card["settings"]
    assert {k: s[k] for k in ("model", "lists_tag", "lists_run", "show", "rank_by", "n_papers")} == {
        "model": "qwen3-32b", "lists_tag": "l", "lists_run": f"lists/{lists.name}", "show": "all", "rank_by": None, "n_papers": 6}
    assert s["people_rule"] == PEOPLE_RULE and "nothing merged" in s["name_rule"] and "counted once" in s["count_rule"]
    assert card["lists_run_people"] == 13                                # the lists run's numbers: the same people here
    assert card["upstream_runs"] == [f"lists/{lists.name}"]
    assert card["inputs"] == read_run_card(lists)["inputs"] and len(card["inputs"]) == 1          # as the lists run records them
    assert card["inputs"][0]["file"].endswith("data/inputs/papers_tune.jsonl") and len(card["inputs"][0]["sha256"]) == 64
    assert card["written"] == {"papers": 6, "spellings": 15, "people": 13, "options": 15, "papers_with_options": 5,
                               "papers_without_spellings": 1, "papers_where_people_differ_from_lists": 0}
    assert card["options_per_paper"] == {"min": 0, "max": 5, "mean": round(15 / 6, 3),
                                         "papers_by_number": {"0": 1, "1": 1, "2": 1, "3": 1, "4": 1, "5": 1}}
    assert card["spellings_per_paper"] == {"min": 0, "max": 5, "mean": round(15 / 6, 3)}
    assert card["people_per_paper"] == {"min": 0, "max": 4, "mean": round(13 / 6, 3)}
    assert card["experiment"]["file"].endswith("people_n.yaml") and "gold" not in json.dumps(options + spellings)
    text = (run / "README.md").read_text()
    assert "status: complete" in text and all(f"`{c}`" in text for c in [*OPTION_COLUMNS, *SPELLING_COLUMNS])


def test_show_k_shows_the_spellings_written_by_the_most_candidates(lists_run, people_exp):
    """show 2, rank_by candidates. p3: C Three (3 candidates), B Two (2); A One and D Four (1 each) are not shown.
    p1: Ann Lee (3), Bo Park (2). p2: Paul Clements (3), then Len Bass (2, written before L. Bass, also 2). p5 and p6
    have at most 2 spellings: all shown. Every spelling stays in spellings.jsonl."""
    lists_run()
    run = run_people(people_exp(show=2, rank_by="candidates"))
    assert texts(run, "p3") == ["C Three", "B Two"] and texts(run, "p1") == ["Ann Lee", "Bo Park"]
    assert texts(run, "p2") == ["Paul Clements", "Len Bass"]
    assert texts(run, "p5") == ["Ivy Chen", "Jo Kim"] and texts(run, "p6") == ["Lou Reed"]
    assert [(r["name"], r["rank"], r["option"]) for r in read(run, "spellings") if r["paper_id"] == "p3"] == [
        ("A One", 3, None), ("B Two", 2, 2), ("C Three", 1, 1), ("D Four", 4, None)]
    card = read_run_card(run)
    assert (card["settings"]["show"], card["settings"]["rank_by"]) == (2, "candidates")
    assert card["written"] == {"papers": 6, "spellings": 15, "people": 13, "options": 9, "papers_with_options": 5,
                               "papers_without_spellings": 1, "papers_where_people_differ_from_lists": 0}
    assert card["options_per_paper"]["max"] == 2 and card["spellings_per_paper"]["max"] == 5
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
    1), 2 "Quin Wrong", 3 "Ann Lee" (the lists step groups "A. Lee; B. Park" with list 1 and shows that list's first
    text). Every member's spellings are options (the fix of 2026-12-09; before it, "A. Lee" and "B. Park" were lost
    and Ann Lee was counted for candidate 1, who wrote "A. Lee"): Ann Lee (candidates 0 and 3), Bo Park, then
    candidate 1's A. Lee and B. Park, then Quin Wrong."""
    lists = listed()
    run = run_people(people_exp())
    p1 = [o for o in read(run, "options") if o["paper_id"] == "p1"]
    assert [(o["option"], o["text"], o["candidates"], o["lists"]) for o in p1] == [
        (1, "Ann Lee", 2, [1, 3]), (2, "Bo Park", 1, [1]), (3, "A. Lee", 1, [1]), (4, "B. Park", 1, [1]),
        (5, "Quin Wrong", 1, [2])]
    assert texts(run, "p2") == ["Max Other", "Eve Stone"]
    card, theirs = read_run_card(run), read_run_card(lists)
    assert card["inputs"] == theirs["inputs"] and card["upstream_runs"] == [f"lists/{lists.name}"]
    assert card["written"]["papers"] == 6 and card["written"]["options"] == card["written"]["spellings"] == len(read(run, "options"))
    top = run_people(people_exp("people_1.yaml", tag="k1", show=1, rank_by="candidates"))
    assert texts(top, "p1") == ["Ann Lee"] and texts(top, "p2") == ["Eve Stone"]         # Eve Stone: 3 of p2's 4 candidates


@pytest.mark.parametrize("options, error, message", [
    ([(["Lou Reed."], [0], [0])], UpstreamError,
     "paper p6: option 1: its names \\['Lou Reed.'\\] are not the names of its shown candidate 0 on one line"),
    ([(["Lou  Reed"], [0], [0])], UpstreamError, "paper p6: option 1: its names \\['Lou  Reed'\\] are not the names"),
    ([([""], [0], [0])], RunConfigError, "paper p6: option 1: its name is empty")])
def test_a_paper_that_fails_the_checks_stops_the_run_before_anything_is_written(lists_run, people_exp, data_root, worked_lists,
                                                                                 options, error, message):
    """An option name that is not on one line as the lists run writes it: its shown candidate's name, put on one line,
    is not the option's name, so the lists run does not fit (since 2026-12-09 the spellings are the candidates' names
    on one line, so such a name never reaches the checks of the rows). An empty name: the rows' check. Either way the
    run stops and writes no card and no row."""
    lists_run({**worked_lists, "p6": options})
    with pytest.raises(error, match=message):
        run_people(people_exp())
    people = data_root / "data" / "runs" / "people"
    assert not people.exists() or [f.name for d in people.iterdir() for f in d.iterdir()] == []


def test_rows_that_fail_the_checks_stop_the_run(lists_run, people_exp, data_root, monkeypatch):
    """A bug that gave two options of a paper the same text never reaches a file."""
    lists_run()
    real = pipeline.paper_rows

    def twice(spellings, show, rank_by):
        options, rows = real(spellings, show, rank_by)
        if len(options) > 1:
            options[1].update(text=options[0]["text"], names=options[0]["names"])
        return options, rows
    monkeypatch.setattr(pipeline, "paper_rows", twice)
    with pytest.raises(RunConfigError, match="paper p1: two options show the same text 'Ann Lee'"):
        run_people(people_exp())
    assert [f.name for d in (data_root / "data" / "runs" / "people").iterdir() for f in d.iterdir()] == []


def test_two_spellings_of_one_person_in_two_lists_are_two_options(lists_run, people_exp, worked_lists):
    """p6: "Ann Lee" in option 1 (candidates 0, 1) and "A. Lee" in option 2 (candidate 2, with Bo Park): both
    spellings are shown, each with its own candidates; the recorded person says they are one (the user, 2026-12-09:
    the merge by surname and first initial joined different people, so nothing is merged)."""
    lists_run({**worked_lists, "p6": [(["Ann Lee"], [0], [0, 1]), (["A. Lee", "Bo Park"], [0, 1], [2])]})
    run = run_people(people_exp())
    assert [(o["option"], o["text"], o["person"], o["candidates"], o["lists"]) for o in read(run, "options") if o["paper_id"] == "p6"] == [
        (1, "Ann Lee", 0, 2, [1]), (2, "A. Lee", 0, 1, [2]), (3, "Bo Park", 1, 1, [2])]
    assert read_run_card(run)["written"]["papers_where_people_differ_from_lists"] == 0     # the lists run's people: 0 and 1


def test_every_member_s_spelling_is_an_option_the_kato_paper(lists_run, people_exp, worked_lists, kato):
    """The fix of 2026-12-09 (conftest.KATO, from lists/2026-12-01_qwen3-32b_starts-all-v3): the lists run's option 2
    shows candidate 1's "Takashi Kato, Shigeo Asano"; its members 18, 22 and 28 wrote "Teruhiko Kato", "Tsuneo
    Kato", "Takeo Kato" (each with "Shigeo Asano"). All four Katos are options, after the shown names by candidate
    number, one candidate each; Shigeo Asano was written by the 4 members. Candidate 5 ("Tadashi Kato") is in a
    flagged list and stays out."""
    options, written = kato
    lists_run({**worked_lists, "p6": options}, written={"p6": written})
    run = run_people(people_exp())
    assert [(o["option"], o["text"], o["person"], o["candidates"], o["lists"]) for o in read(run, "options")
            if o["paper_id"] == "p6"] == [
        (1, "Ken Ito", 0, 1, [1]), (2, "Takashi Kato", 1, 1, [2]), (3, "Shigeo Asano", 2, 4, [2]),
        (4, "Teruhiko Kato", 1, 1, [2]), (5, "Tsuneo Kato", 1, 1, [2]), (6, "Takeo Kato", 1, 1, [2])]
    card = read_run_card(run)
    assert card["written"]["spellings"] == 14 + 6 and card["written"]["people"] == 12 + 3
    assert card["written"]["papers_where_people_differ_from_lists"] == 0


def test_the_flags_the_lists_run_excluded_keep_a_member_s_spelling_out(lists_run, people_exp, worked_lists, kato):
    """The flags come from the lists run's settings.exclude_flags and are recorded: with the design's flags a member's
    "Teruhiko Kato, Jr" (comma_in_name) stays out; a lists run that excluded no flag lets it in."""
    options, written = kato
    written = {**written, 18: ["Teruhiko Kato, Jr", "Shigeo Asano"]}
    lists_run({**worked_lists, "p6": options}, written={"p6": written})
    run = run_people(people_exp())
    assert "Teruhiko Kato, Jr" not in texts(run, "p6") and "Tsuneo Kato" in texts(run, "p6")
    assert read_run_card(run)["settings"]["exclude_flags"] == EXCLUDE
    lists_run({**worked_lists, "p6": options}, written={"p6": written}, tag="l0", exclude=())
    loose = run_people(people_exp(name="people_l0.yaml", lists_tag="l0", tag="n0"))
    assert "Teruhiko Kato, Jr" in texts(loose, "p6") and read_run_card(loose)["settings"]["exclude_flags"] == []


def test_the_schmitz_and_imai_pairs_are_four_options(lists_run, people_exp, worked_lists):
    """The real case (lists run lists/2026-12-01_qwen3-32b_starts-all-v3): "Karen L. Schmitz" / "Kathryn H. Schmitz"
    and "Tetsuo Imai" / "Toshio Imai" share surname and first initial. All four are shown."""
    lists_run({**worked_lists, "p6": [(["Karen L. Schmitz", "Tetsuo Imai"], [0, 1], [0]),
                                      (["Kathryn H. Schmitz", "Toshio Imai"], [0, 1], [1])]})
    run = run_people(people_exp())
    assert texts(run, "p6") == ["Karen L. Schmitz", "Tetsuo Imai", "Kathryn H. Schmitz", "Toshio Imai"]


def test_a_name_holding_the_separator_of_the_line_stops_the_run(lists_run, people_exp, data_root, worked_lists):
    """The names question joins the names by "; ": a name with a ";" would read as two. None of the real lists runs
    holds one (counted 2026-12-09); a run that met one stops before anything is written."""
    lists_run({**worked_lists, "p6": [(["Lou Reed; Kay Moss"], [0], [0])]})
    with pytest.raises(RunConfigError, match="paper p6: option 1: its name 'Lou Reed; Kay Moss' holds ';'"):
        run_people(people_exp())
    assert [f.name for d in (data_root / "data" / "runs" / "people").iterdir() for f in d.iterdir()] == []


@pytest.mark.parametrize("options, mine, theirs", [
    # the lists run split what is one person here: "Lou Reed" under its numbers 0 and 1 (it numbered over other spellings)
    ([(["Lou Reed"], [0], [0]), (["Lou Reed", "Kay Moss"], [1, 2], [1])], ["Lou Reed", "Kay Moss"], 3),
    # the lists run joined what are two people here: "Peter Wurman" and "Adam Wurman" under its one number 0
    ([(["Peter Wurman"], [0], [0]), (["Adam Wurman"], [0], [1])], ["Peter Wurman", "Adam Wurman"], 1)])
def test_the_papers_whose_people_differ_from_the_lists_run_s_are_counted_not_refused(lists_run, people_exp, worked_lists,
                                                                                    options, mine, theirs):
    """The lists run numbered its people over every spelling of every kept candidate, this step over the options'
    names: where the two tell another number of people apart, the paper is counted (the spellings shown do not
    depend on it)."""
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


GROUPS = {"first8": 8, "first16": 16, "all": "all"}                 # the user, 2026-12-09: three groups
MODELS = {"": "qwen3-32b", "_72b": "qwen2.5-72b"}                     # two models, one code: config only


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("suffix", MODELS)
def test_the_design_s_files_load_and_read_their_group_s_lists_run(group, suffix):
    """Six experiment files, one per model and group, every spelling shown; each reads the lists run of its model with
    the first 8, the first 16 or all 32 candidates of each paper's pool."""
    exp = load_experiment(f"people_starts_{group}_v3{suffix}.yaml")
    tag = f"starts-{group}-v3c" if suffix == "" else f"starts-{group}-v3"   # Qwen3-32B's v3 and v3b runs of 2026-12-09: rules before
    assert (exp["tag"], exp["lists_tag"]) == (tag, f"starts-{group}-v3")
    assert (exp["step"], exp["model"], exp["show"], exp["rank_by"]) == ("people", MODELS[suffix], "all", None)
    assert exp["papers"] == ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"]
    from starts_choice.lists.pipeline import load_experiment as lists_experiment
    lists = lists_experiment(f"lists_{exp['file'].name.removeprefix('people_')}")
    assert (lists["tag"], lists["model"], lists["papers"]) == (exp["lists_tag"], exp["model"], exp["papers"])
    assert lists["first_candidates"] == GROUPS[group]
    every = lists_experiment(f"lists_starts_all_v3{suffix}.yaml")      # the group's lists run differs from all 32 only there
    same = [k for k in every if k not in ("description", "tag", "first_candidates", "file")]
    assert {k: lists[k] for k in same} == {k: every[k] for k in same}
