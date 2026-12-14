"""results.py: the reader of a choose run refuses a run of another step and a row missing a column; the README lists
every column; option_names gives back, for an option id of a row, the names the prompt showed for it."""

import json

import pytest

from gen_select.choose.questions import lists, names
from gen_select.choose.results import CHOICE_COLUMNS, CHOICES_FILE, iter_choices, option_ids, option_names, run_readme
from shared_core.authorship.lists import NAME_JOIN
from shared_core.common.answer_runs.rows import RowSchemaError
from shared_core.common.config import runs_dir
from shared_core.common.runs import UpstreamError, write_run_card


def _run(step, name, row):
    d = runs_dir(step) / name
    d.mkdir(parents=True)
    (d / CHOICES_FILE).write_text(json.dumps(row) + "\n", encoding="utf-8")
    write_run_card(d, status="complete")
    return f"{step}/{name}"


def test_another_step_and_a_missing_column_are_refused():
    full = {key: None for key in CHOICE_COLUMNS}
    with pytest.raises(UpstreamError):
        list(iter_choices(_run("select", "not-choose", full)))
    with pytest.raises(RowSchemaError):
        list(iter_choices(_run("choose", "missing", {k: v for k, v in full.items() if k != "shown"})))
    assert list(iter_choices(_run("choose", "ok", full))) == [full]


def test_the_readme_explains_every_column():
    text = run_readme({"run_id": "r", "settings": {"question": "lists", "n_orders": 3, "seed": 42}})
    assert all(f"| {k} |" in text for k in CHOICE_COLUMNS) and "seed 42" in text


LISTS_LINE = {"lists": [{"list_id": 0, "shown_text": "The authors are:\n\nJosé Luis  Reynoso; Carlos\nSáinz.", "people": [0, 1]},
                        {"list_id": 1, "shown_text": "Cy Chen", "people": [2]},
                        {"list_id": 2, "shown_text": "Di Diaz; Ann Adams.", "people": [3, 4]}]}
NAMES_LINE = {"people": [{"person": 0, "name": "Sharon L. Tan  \nChen", "spellings": {}},
                         {"person": 1, "name": "A. One.", "spellings": {}}]}


def test_option_names_are_the_names_the_prompt_showed():
    assert option_names("lists", LISTS_LINE, 2) == ["Di Diaz", "Ann Adams"]          # the docstring's example
    assert option_names("lists", LISTS_LINE, 0) == ["José Luis Reynoso", "Carlos Sáinz"]
    assert option_names("names", NAMES_LINE, 0) == ["Sharon L. Tan Chen"]
    for question, module, line in (("lists", lists, LISTS_LINE), ("names", names, NAMES_LINE)):
        shown = module.options_of(line, "all", None)                                    # what the prompt numbered
        assert [NAME_JOIN.join(option_names(question, line, o["id"])) for o in shown] == [o["text"] for o in shown]


def test_option_names_refuses_an_unknown_question_or_id():
    with pytest.raises(ValueError, match="unknown question"):
        option_names("letters", LISTS_LINE, 0)
    with pytest.raises(ValueError, match="no list 9"):
        option_names("lists", LISTS_LINE, 9)
    with pytest.raises(ValueError, match="no person 2"):
        option_names("names", NAMES_LINE, 2)


def test_option_ids_are_what_options_of_selects_before_the_shuffle():
    assert option_ids("lists", LISTS_LINE, "all", None) == [0, 1, 2]
    assert option_ids("names", NAMES_LINE, "all", None) == [0, 1]
    ranked = {**LISTS_LINE, "ranks": {"total_probability": [2, 0, 1]}}
    assert option_ids("lists", ranked, 2, "total_probability") == [2, 0]                # the rule's order, top k
    one = {"lists": LISTS_LINE["lists"][1:2]}
    assert option_ids("lists", one, "all", None) == [1]           # a paper with one list is not asked, its option is
    with pytest.raises(ValueError, match="unknown question"):
        option_ids("letters", LISTS_LINE, "all", None)
