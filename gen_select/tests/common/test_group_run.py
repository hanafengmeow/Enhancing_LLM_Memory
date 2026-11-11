"""group_run.py (moved from select/pipeline.py): a Step 2 run that fits is returned; one that is not complete, was made
with another model, did not rank by the rule named, or whose sample run used another papers file is refused; no rule
named (options in the order first written) needs no ranking; a people's rule is looked up among the run's people's
rules, never among its lists' rules, and a run made before the people's rules is refused."""

import json

import pytest

from gen_select.common.group_run import check_group_run
from shared_core.common.config import path
from gen_select.group.results import RANKED_PEOPLE
from shared_core.common.runs import UpstreamError, resolve_run

ANSWERS = [["A. One; B. Two"] * 2, ["C. Three", "D. Four"]]


def _papers():
    return path("data") / "inputs" / "papers_9108.csv"


def test_a_run_that_fits_is_returned_with_or_without_a_rule(make_group_run):
    ref, _ = make_group_run("gr-ok", ANSWERS)
    assert check_group_run(ref, "qwen3-32b", "count_then_names", _papers()) == resolve_run(ref)
    assert check_group_run(ref, "qwen3-32b", None, _papers()) == resolve_run(ref)


@pytest.mark.parametrize("case", ["model", "rule", "papers", "incomplete"])
def test_a_run_that_does_not_fit_is_refused(make_group_run, case):
    ref, _ = make_group_run(f"gr-bad-{case}", ANSWERS, model="qwen3-8b" if case == "model" else "qwen3-32b",
                            papers_sha256="0" * 64 if case == "papers" else None)
    if case == "incomplete":                                    # a run stopped before it completed
        card = resolve_run(ref) / "run.json"
        card.write_text(json.dumps({**json.loads(card.read_text(encoding="utf-8")), "status": "started"}),
                        encoding="utf-8")
    with pytest.raises(UpstreamError):
        check_group_run(ref, "qwen3-32b", "name_frequency" if case == "rule" else "count_then_names", _papers())


def test_a_peoples_rule_is_checked_against_the_runs_peoples_rules(make_group_run):
    ref, _ = make_group_run("gr-people", ANSWERS, rankings=("count_then_names", "total_probability"))
    assert check_group_run(ref, "qwen3-32b", "answer_count", _papers(), RANKED_PEOPLE) == resolve_run(ref)
    with pytest.raises(UpstreamError):                    # ranked the lists by it, not the people
        check_group_run(ref, "qwen3-32b", "total_probability", _papers(), RANKED_PEOPLE)
    with pytest.raises(UpstreamError):                    # a people's rule is no rule of the lists
        check_group_run(ref, "qwen3-32b", "answer_count", _papers())
    card = resolve_run(ref) / "run.json"                  # a run made before the people's rules: no such setting
    old = json.loads(card.read_text(encoding="utf-8"))
    old["settings"].pop(RANKED_PEOPLE)
    card.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(UpstreamError):
        check_group_run(ref, "qwen3-32b", "answer_count", _papers(), RANKED_PEOPLE)
    assert check_group_run(ref, "qwen3-32b", "count_then_names", _papers()) == resolve_run(ref)
