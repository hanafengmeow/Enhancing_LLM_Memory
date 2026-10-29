"""fetch.py: a complete run whose data file is not here is fetched (core/scripts/fetch.py for that run, online) and
checked again; a failed fetch, or a file still missing after it, is refused; a run that is not complete is never
fetched."""

import types

import pytest

from gen_select.common.fetch import complete_run_here
from shared_core.common.config import runs_dir
from shared_core.common.runs import UpstreamError, write_run_card


def _run(name, status="complete"):
    d = runs_dir("group") / name
    d.mkdir(parents=True)
    write_run_card(d, status=status)
    return d


def _runner(calls, make=None, code=0):
    def run(cmd, env):
        calls.append((cmd, env["HF_HUB_OFFLINE"]))
        if make is not None:
            make.write_text("{}\n", encoding="utf-8")
        return types.SimpleNamespace(returncode=code)
    return run


def test_a_missing_file_is_fetched_then_read():
    d, calls = _run("on-hf"), []
    assert complete_run_here("group/on-hf", "group", "groups.jsonl", run=_runner(calls, d / "groups.jsonl")) == d
    assert calls[0][0][-4:] == ["--experiment", "gen_select", "--runs", "group/on-hf"] and calls[0][1] == "0"


@pytest.mark.parametrize("case", ["fails", "still-missing", "incomplete"])
def test_a_fetch_that_does_not_bring_the_file_is_refused(case):
    d, calls = _run(case, status="started" if case == "incomplete" else "complete"), []
    run = _runner(calls, code=1 if case == "fails" else 0)
    with pytest.raises(UpstreamError):
        complete_run_here(f"group/{case}", "group", "groups.jsonl", run=run)
    assert (calls == []) == (case == "incomplete")
