"""pool_binding.py: the pool bound by its exact reference (design 8): complete, of the run's model, built from an answer
run of the same input files, of the K the pools table says (first_candidates, or without it the answer run's
n_candidates); a reference with no run refused. The recognize step's own refusals of these cases: tests/recognize/test_pipeline.py."""

import pytest

from shared_core.common.runs import UpstreamError, run_ref

from popqa.common.pool_binding import bind_pool

from ..recognize.conftest import ANSWER, JUDGE, POOLS, merge_row, write_chain   # noqa: F401  (write_chain: a fixture)


def test_a_pool_that_fits_is_bound_with_its_rows_and_its_whole_chain(write_chain):
    """Design 8: the run card records the chain of upstream runs (answer shards, judge, merge), not the pool alone."""
    run = write_chain(16, [merge_row("popqa:1", ["a", "b"]), merge_row("popqa:2", [])])
    got = bind_pool(POOLS[16], "qwen3-32b", 16)
    assert run_ref(got["run"]) == run_ref(run) == POOLS[16] and (got["model"], got["k"]) == ("qwen3-32b", 16)
    assert got["options"]["popqa:2"]["options"] == [] and len(got["options"]["popqa:1"]["options"]) == 2
    assert got["upstream"] == [ANSWER, JUDGE, POOLS[16]]


def test_the_32_start_pool_takes_its_k_from_the_answer_run(write_chain):
    write_chain(32, [merge_row("popqa:1", ["a"])], first_candidates=None)
    assert bind_pool(POOLS[32], "qwen3-32b", 32)["options"]["popqa:1"]["options"][0]["text"] == "a"
    with pytest.raises(UpstreamError):
        bind_pool(POOLS[32], "qwen3-32b", 16)


def test_without_a_model_or_k_they_are_read_from_the_chain(write_chain):
    """The frequency control binds a merge run by its reference alone: the model is the merge run's, K the binding's."""
    write_chain(32, [merge_row("popqa:1", ["a"])], first_candidates=None)
    got = bind_pool(POOLS[32], None, None)
    assert (got["model"], got["k"]) == ("qwen3-32b", 32)


@pytest.mark.parametrize("change", [{"status": "started"}, {"model": "qwen3-14b"}, {"manifest": "file,source,sha256\n"},
                                    {"n_candidates": 16, "first_candidates": None}])
def test_a_pool_that_does_not_fit_is_refused(write_chain, change):
    write_chain(8, [merge_row("popqa:1", ["a"])], **{"first_candidates": "k", **change})
    with pytest.raises(UpstreamError):
        bind_pool(POOLS[8], "qwen3-32b", 8)


def test_a_reference_with_no_run_is_refused(inputs):
    with pytest.raises(UpstreamError):
        bind_pool(POOLS[8], "qwen3-32b", 8)
