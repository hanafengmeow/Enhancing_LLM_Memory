"""An options run that is not of the input files and papers read here is refused."""

import pytest

from shared_core.common.runs import UpstreamError

from starts_choice.common.upstream import check_options_run


def _run(sha=("aa" * 32,), n=2, papers=("p1", "p2")):
    return {"card": {"inputs": [{"sha256": s} for s in sha], "settings": {"n_papers": n}}, "options": {p: [] for p in papers}}


def test_a_run_of_these_input_files_and_papers_passes():
    check_options_run(_run(), "lists/x", ["p1", "p2"], ["aa" * 32])
    check_options_run(_run(papers=("p1",)), "people/x", ["p1", "p2"], ["aa" * 32])      # a paper without an option is no row


@pytest.mark.parametrize("run, ids, sha, message", [
    (_run(sha=("bb" * 32,)), ["p1", "p2"], ["aa" * 32], "lists/x: its input files have the sha256 \\['bbbbbbbb'\\], the input files read here \\['aaaaaaaa'\\]"),
    (_run(sha=()), ["p1", "p2"], ["aa" * 32], "its input files have the sha256 \\[\\]"),
    (_run(sha=(None,)), ["p1", "p2"], ["aa" * 32], "its input files have the sha256 \\[None\\]"),
    (_run(n=3), ["p1", "p2"], ["aa" * 32], "a run of 3 papers \\(0 of them not in the input files\\), the input files hold 2"),
    (_run(papers=("p1", "p9")), ["p1", "p2"], ["aa" * 32], "a run of 2 papers \\(1 of them not in the input files\\)")])
def test_another_run_is_refused(run, ids, sha, message):
    with pytest.raises(UpstreamError, match=message):
        check_options_run(run, "lists/x", ids, sha)
