"""results.py: load_greedy reads a complete greedy run's answers and refuses a run of another step, an incomplete run
and a run without its answers file (never an empty baseline in silence)."""

import json

import pytest

from gen_select.greedy.results import GREEDY_FILE, load_greedy
from shared_core.common.config import runs_dir
from shared_core.common.files import compress_jsonl
from shared_core.common.runs import UpstreamError, write_run_card

ROW = {"paper_id": "x", "batch_index": 0, "text": "A. B", "finish_reason": "stop", "n_tokens": 3}


def _run(step, name, status="complete", rows=(ROW,), compress=False):
    d = runs_dir(step) / name
    d.mkdir(parents=True)
    if rows is not None:
        (d / GREEDY_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        if compress:
            compress_jsonl(d / GREEDY_FILE)
    write_run_card(d, status=status)
    return f"{step}/{name}"


def test_a_complete_greedy_run_is_read_plain_or_compressed():
    assert load_greedy(_run("greedy", "ok")) == [ROW]
    assert load_greedy(_run("greedy", "packed", compress=True)) == [ROW]


@pytest.mark.parametrize("ref", [lambda: _run("sample", "other-step"), lambda: _run("greedy", "half", status="started"),
                                 lambda: _run("greedy", "no-file", rows=None)])
def test_a_wrong_upstream_is_refused(ref):
    with pytest.raises(UpstreamError):
        load_greedy(ref())
