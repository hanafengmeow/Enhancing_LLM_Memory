"""The bound people pool (common/pool_binding.py, design section 8), shared by the recognize step and the select
step's frequency control: a people run named by its run reference, checked against the model, the input files'
sha256 and its completeness; a paper absent from the sparse people run is an empty pool only when the run counts it
(options_per_paper.papers_by_number["0"]) and its bound lists run holds no option for it, else refused."""

import importlib.util
from pathlib import Path

import pytest

from shared_core.common.runs import UpstreamError, run_ref

from starts_choice.common.pool_binding import bind_people_pool, pool_k

# The people and lists runs written by hand are the recognize tests' (tests/recognize/conftest.py); its fixtures are
# taken over here by name, so the worked pool is written once.
_spec = importlib.util.spec_from_file_location(
    "recognize_test_pool", Path(__file__).resolve().parents[1] / "recognize" / "conftest.py")
_pool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pool)
pool_run, example = _pool.pool_run, _pool.example

IDS = ["p1", "p2", "p3", "p4", "p5", "p6"]          # the papers of the input file (tests/conftest.PAPERS)


def _bind(people, model="qwen3-32b", ids=IDS):
    papers = people.parents[3] / "data" / "inputs" / "papers_tune.jsonl"
    return bind_people_pool(run_ref(people), model, [papers], list(ids))


def test_a_sparse_people_run_binds_and_its_absent_paper_is_a_confirmed_empty_pool(pool_run, example):
    """p4 has no spelling: the people run has no row for it, counts 1 paper with 0 options, and the lists run holds no
    option for it. It is an empty pool, named as such; every other paper keeps its options in their numbers' order."""
    people = pool_run()
    bound = _bind(people)
    assert bound["people_run"] == run_ref(people)
    assert bound["lists_run"] == bound["card"]["settings"]["lists_run"] and bound["lists_run"].startswith("lists/")
    assert bound["empty"] == ["p4"]
    assert {pid: [o["text"] for o in rows] for pid, rows in bound["options"].items()} == example.POOL
    assert [o["option"] for o in bound["options"]["p3"]] == list(range(1, 11))


@pytest.mark.parametrize("zero", [0, 2])
def test_an_absent_paper_the_people_run_does_not_count_is_refused(pool_run, zero):
    """papers_by_number["0"] must equal the papers absent from the options: 0 (the run says every paper has options)
    or 2 (one more than are absent) is refused, never read as an empty pool."""
    with pytest.raises(UpstreamError, match="p4|papers_by_number"):
        _bind(pool_run(zero=zero))


def test_an_absent_paper_with_options_in_the_lists_run_is_refused(pool_run, example):
    """The lists run must confirm zero: a lists option for p4 while the people run has no spelling for it is refused."""
    with pytest.raises(UpstreamError, match="p4"):
        _bind(pool_run(lists_pool={**example.POOL, "p4": ["Hal Young"]}))


def test_two_absent_papers_counted_as_one_are_refused(pool_run, example):
    pool = {k: v for k, v in example.POOL.items() if k != "p5"}
    with pytest.raises(UpstreamError, match="p5|papers_by_number"):
        _bind(pool_run(pool=pool, lists_pool=example.POOL, zero=1))


def test_a_people_run_of_another_model_is_refused(pool_run):
    with pytest.raises(UpstreamError, match="model"):
        _bind(pool_run(), model="qwen3-14b")


@pytest.mark.parametrize("change, message", [
    ({"status": "started"}, "no complete people run"),
    ({"lists_status": "started"}, "no complete lists run"),
    ({"sha256": "0" * 64}, "sha256"),
    ({"n_papers": 5}, "a run of 5 papers")])
def test_an_incomplete_or_unfitting_people_run_is_refused(pool_run, change, message):
    with pytest.raises(UpstreamError, match=message):
        _bind(pool_run(**change))


def test_a_people_run_holding_a_paper_not_in_the_inputs_is_refused(pool_run, example):
    with pytest.raises(UpstreamError, match="not in the input files"):
        _bind(pool_run(pool={**example.POOL, "p9": ["Zed Nobody"]}))


def test_a_reference_that_is_no_people_run_is_refused(pool_run):
    people = pool_run()
    lists = _bind(people)["lists_run"]
    papers = people.parents[3] / "data" / "inputs" / "papers_tune.jsonl"
    with pytest.raises(UpstreamError, match="not a run of the people step"):
        bind_people_pool(lists, "qwen3-32b", [papers], IDS)


def _lists_card(people):
    from shared_core.common.runs import read_run_card, resolve_run
    return read_run_card(resolve_run(read_run_card(people)["settings"]["lists_run"]))


@pytest.mark.parametrize("first, answer_n, k", [(8, (32, 32), 8), (16, (32, 32), 16), (None, (32, 32), 32),
                                                ("all", (16, 16), 16)])
def test_pool_k_is_the_lists_run_s_first_candidates_or_its_answer_runs_n_candidates(pool_run, first, answer_n, k):
    """K of a pool: the lists run's first_candidates; "all", or the key absent (lists/2026-12-01_qwen3-32b_starts-all-v3
    predates it), means every candidate of its answer runs, their n_candidates."""
    assert pool_k(_lists_card(pool_run(first_candidates=first, answer_n=answer_n))) == k


@pytest.mark.parametrize("change, message", [({"answer_n": (32, 16)}, "n_candidates"),
                                             ({"answer_status": "started"}, "no complete answer run")])
def test_pool_k_refuses_answer_runs_that_do_not_say_one_k(pool_run, change, message):
    with pytest.raises(UpstreamError, match=message):
        pool_k(_lists_card(pool_run(first_candidates=None, **change)))


def test_the_binding_checks_the_table_s_k_and_returns_the_pool_s(pool_run):
    """A pool of the first 8 starts bound as K 8 binds (its K returned); bound as K 16 it is refused; a pool of every
    one of 32 starts, its lists card without first_candidates, binds as K 32 only."""
    people = pool_run()
    papers = [people.parents[3] / "data" / "inputs" / "papers_tune.jsonl"]
    assert bind_people_pool(run_ref(people), "qwen3-32b", papers, IDS, k=8)["k"] == 8
    with pytest.raises(UpstreamError, match="first 8"):
        bind_people_pool(run_ref(people), "qwen3-32b", papers, IDS, k=16)
    every = pool_run(tag="all", first_candidates=None)
    assert bind_people_pool(run_ref(every), "qwen3-32b", papers, IDS, k=32)["k"] == 32
    with pytest.raises(UpstreamError, match="first 32"):
        bind_people_pool(run_ref(every), "qwen3-32b", papers, IDS, k=8)


def test_the_binding_names_the_whole_upstream_chain(pool_run):
    """Design 8: the people run, its lists run, that run's judge run and answer runs."""
    from shared_core.common.runs import read_run_card
    people = pool_run()
    bound = _bind(people)
    lists = _lists_card(people)["settings"]
    assert bound["chain"] == {"people": run_ref(people), "lists": bound["lists_run"], "judge": lists["judge_run"],
                              "answer": lists["answer_runs"]}
    assert len(bound["chain"]["answer"]) == 2 and read_run_card(people)["settings"]["lists_run"] == bound["lists_run"]
