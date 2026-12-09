"""Reading a people run back: the options by paper, the run of a tag, and what the loader refuses."""

import gzip
import json
import re
from pathlib import Path

import pytest

from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import UpstreamError

from starts_choice.people.pipeline import run_people
from starts_choice.people.results import (NAME_SEPARATOR, OPTION_COLUMNS, OPTIONS_FILE, SPELLING_COLUMNS, SPELLINGS_FILE,
                                          STEP, load_options, run_of_tag, run_readme)


def test_the_names_of_the_interface():
    assert (STEP, OPTIONS_FILE, SPELLINGS_FILE, NAME_SEPARATOR) == ("people", "options.jsonl", "spellings.jsonl", "; ")
    assert list(OPTION_COLUMNS) == ["paper_id", "option", "text", "names", "spelling", "person", "candidates", "lists"]
    assert list(SPELLING_COLUMNS) == ["paper_id", "spelling", "name", "person", "candidates", "lists", "rank", "option"]


def test_the_options_are_read_back_by_paper(lists_run, people_exp):
    """The worked example: p4 has no spelling, so no entry; every option's names is its one text, as a lists option's
    names are the names of its text."""
    lists_run()
    run = run_people(people_exp())
    got = load_options(run)
    assert sorted(got["options"]) == ["p1", "p2", "p3", "p5", "p6"]
    assert [(o["option"], o["text"]) for o in got["options"]["p1"]] == [(1, "Ann Lee"), (2, "Bo Park"), (3, "Quin Wrong")]
    assert all(o["names"] == [o["text"]] for rows in got["options"].values() for o in rows)
    assert got["card"]["written"]["options"] == sum(len(v) for v in got["options"].values()) == 15
    assert got["card"]["settings"]["show"] == "all" and load_options(f"people/{run.name}")["options"] == got["options"]
    assert run_of_tag("n", "qwen3-32b") == run
    with pytest.raises(UpstreamError, match="0 complete runs tagged other under people/"):
        run_of_tag("other", "qwen3-32b")


def test_a_run_that_does_not_hold_what_it_recorded_is_refused(lists_run, people_exp):
    lists = lists_run()
    run = run_people(people_exp())
    with pytest.raises(UpstreamError, match="not a run of the people step"):
        load_options(lists)
    rows = list(iter_jsonl_resume(run / "options.jsonl"))

    def write(rows):
        with gzip.open(run / "options.jsonl.gz", "wt", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
    write(rows[:-1])                                                     # p6's one option gone: a row and a paper fewer
    with pytest.raises(UpstreamError, match="14 options of 4 papers, run.json recorded 15 of 5"):
        load_options(run)
    write([*rows, {**rows[-1], "option": 2}])                            # a row more than recorded
    with pytest.raises(UpstreamError, match="16 options of 5 papers, run.json recorded 15 of 5"):
        load_options(run)
    write([{**r, "option": r["option"] + 1} if i == 1 else r for i, r in enumerate(rows)])
    with pytest.raises(UpstreamError, match="option 3 of paper p1 is out of order"):
        load_options(run)
    write([rows[1], rows[0], *rows[2:]])                                 # the same rows, two of them swapped
    with pytest.raises(UpstreamError, match="option 2 of paper p1 is out of order"):
        load_options(run)
    write([*rows[:3], rows[2], *rows[3:]])                               # a duplicate row
    with pytest.raises(UpstreamError, match="option 3 of paper p1 is out of order"):
        load_options(run)
    write(rows)
    card = json.loads((run / "run.json").read_text())
    (run / "run.json").write_text(json.dumps({**card, "written": {}}))   # an empty record is no pass
    with pytest.raises(UpstreamError, match="run.json recorded None of None"):
        load_options(run)
    (run / "run.json").write_text(json.dumps({**card, "status": "started"}))
    with pytest.raises(UpstreamError, match="no complete people run"):
        load_options(run)
    (run / "run.json").write_text(json.dumps(card))
    assert len(load_options(run)["options"]) == 5
    (run / "options.jsonl.gz").unlink()
    with pytest.raises(UpstreamError, match="has no options.jsonl.gz here; fetch it: .*--experiment starts_choice --runs people/"):
        load_options(run)
    with pytest.raises(UpstreamError, match="no complete people run"):
        load_options("people/2026-01-01_qwen3-32b_missing")


def test_a_run_s_readme_names_every_column_and_the_settings(lists_run, people_exp):
    lists_run()
    run = run_people(people_exp("people_2.yaml", show=2, rank_by="candidates"))
    text = (run / "README.md").read_text()
    assert all(f"| `{c}` |" in text for c in [*OPTION_COLUMNS, *SPELLING_COLUMNS]) and text.startswith(f"# {run.name}\n")
    assert "spellings shown: 2 " in text and "ranked by: candidates" in text and "lists run: lists/" in text
    assert "papers_tune.jsonl (" in text and "people_2.yaml" in text
    assert run_readme({"run_id": "x"}).startswith("# x")                 # a card without its parts still gives a page


def test_every_column_is_in_the_step_readme():
    text = (Path(__file__).resolve().parents[2] / "src" / "starts_choice" / "people" / "README.md").read_text()
    metrics = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", text, re.S | re.M).group(1)
    assert not {*OPTION_COLUMNS, *SPELLING_COLUMNS} - set(re.findall(r"`([a-z_]+)`", metrics))
