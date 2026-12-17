"""sources/starts_lists.py: per order the author list behind the number the model wrote; a paper not asked answers
with its one option; runs that do not fit each other are refused."""

import pytest
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from starts_runs import IDS

from analysis.score.answers import Answer
from analysis.score.sources import SOURCES, starts_lists

from ..conftest import LISTS_SOURCE, OPTIONS, SHOWN, WRITTEN

SPEC = {k: v for k, v in LISTS_SOURCE.items() if k != "kind"}


def test_the_kind_is_registered_with_its_keys():
    assert SOURCES["starts_lists"] is starts_lists
    assert set(SOURCES) == {"starts_lists", "starts_names", "starts_pool", "gen_select_lists", "gen_select_names", "bipo_answers",
                            "caa_answers", "recognition_select"}
    assert starts_lists.KEYS == ("folder", "inputs", "choose_tag", "shards", "read_shards", "lists_tag")
    starts_lists.check_section(SPEC, "x.yaml")
    for change in ({"lists_tag": ""}, {"shards": 0}, {"read_shards": "some"}):
        with pytest.raises(ConfigError):
            starts_lists.check_section({**SPEC, **change}, "x.yaml")


def test_the_answer_of_an_order_is_the_list_behind_the_written_number(asked_lists):
    lists, choose = asked_lists(answer_runs=["answer/a1", "answer/a2"])
    got = starts_lists.load(SPEC, "qwen3-32b")
    assert got["answers"]["p1"] == [Answer("Ann Lee; Bo Park"), Answer("Ann Lee; Bo Park")]       # "2" then "1" of the rotated order
    assert got["answers"]["p2"] == [Answer("Max Other"), Answer("")]                               # "7": no number of the question
    assert got["answers"]["p3"] == [Answer("Flo Ward; Gus Hill"), Answer("Flo Ward; Gus Hill")]
    assert got["answers"]["p5"] == [Answer("Ivy Chen"), Answer("Ivy Chen; Jo Kim")]
    assert got["answers"]["p4"] == [Answer("Pat Guess")] and got["orders"]["p4"] == 0              # not asked: its one option
    assert got["orders"] == {"p1": 2, "p2": 2, "p3": 2, "p4": 0, "p5": 2, "p6": 2} and got["read_ids"] == IDS
    assert all(not a.read and a.finish_reason == "stop" for answers in got["answers"].values() for a in answers)
    assert got["settings"]["lists_run"] == lists and got["settings"]["choose_runs"] == choose
    assert got["upstream_runs"] == [*choose, lists] and got["answer_runs"] == ["answer/a1", "answer/a2"] and got["readers"] == {}
    assert got["kind"] == "starts_lists" and got["folder"] == "starts_choice" and len(got["papers"]) == 6


def test_a_paper_without_any_option_answers_with_nothing(starts):
    options = {k: v for k, v in OPTIONS.items() if k != "p4"}
    starts.choose("c", 3, WRITTEN, "lists", starts.lists("l", options), shown=SHOWN)
    assert starts_lists.load(SPEC, "qwen3-32b")["answers"]["p4"] == [Answer("")]


def test_named_shards_give_their_papers_only(asked_lists):
    asked_lists(skip=(2,))
    with pytest.raises(UpstreamError, match="shard 2 of 3 is missing"):
        starts_lists.load(SPEC, "qwen3-32b")
    got = starts_lists.load({**SPEC, "read_shards": [1, 3]}, "qwen3-32b")
    assert sorted(got["answers"]) == ["p1", "p3", "p4", "p6"] and got["read_ids"] == ["p1", "p3", "p4", "p6"]


def test_runs_that_do_not_fit_each_other_are_refused(starts):
    lists = starts.lists("l", OPTIONS)
    with pytest.raises(UpstreamError, match="shard 1 of 3 is missing"):
        starts_lists.load(SPEC, "qwen3-32b")
    starts.choose("c", 3, WRITTEN, "lists", "lists/another", shown=SHOWN)
    with pytest.raises(UpstreamError, match="asked about lists/another, the lists run read here is " + lists):
        starts_lists.load(SPEC, "qwen3-32b")
    with pytest.raises(UpstreamError, match="0 complete runs tagged nowhere under lists/"):
        starts_lists.load({**SPEC, "lists_tag": "nowhere"}, "qwen3-32b")
    starts.choose("d", 3, WRITTEN, "lists", lists, shown={**SHOWN, "p1": [1, 2, 3]})
    with pytest.raises(UpstreamError, match="paper p1, order 0: the question shows the options \\[1, 2, 3\\]"):
        starts_lists.load({**SPEC, "choose_tag": "d"}, "qwen3-32b")
    starts.choose("e", 3, {k: v for k, v in WRITTEN.items() if k != "p6"}, "lists", lists, shown=SHOWN)
    with pytest.raises(UpstreamError, match="1 paper\\(s\\) have 2 options or more and no question .*the first: p6"):
        starts_lists.load({**SPEC, "choose_tag": "e"}, "qwen3-32b")
    other = starts.lists("m", OPTIONS, sha=["f" * 64])
    starts.choose("f", 3, WRITTEN, "lists", other, shown=SHOWN)
    with pytest.raises(UpstreamError, match="its input files have the sha256 \\['ffffffff'\\]"):
        starts_lists.load({**SPEC, "choose_tag": "f", "lists_tag": "m"}, "qwen3-32b")
    starts.choose("g", 3, WRITTEN, "people", lists, shown=SHOWN)
    with pytest.raises(UpstreamError, match="ask about a people run, a lists run's options are read here"):
        starts_lists.load({**SPEC, "choose_tag": "g"}, "qwen3-32b")
