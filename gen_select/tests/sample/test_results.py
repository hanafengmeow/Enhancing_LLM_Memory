"""results.py: iter_samples reads a complete sample run's answers, plain or compressed, and refuses a run of another
step, an incomplete run, a run without its answers file and a row without the columns of results.SAMPLE_COLUMNS (the
teammate's format: one row per paper with a list of texts and no log p)."""

import json

import pytest

from gen_select.common.rows import RowSchemaError
from gen_select.sample.results import SAMPLES_FILE, iter_samples
from shared_core.common.config import runs_dir
from shared_core.common.files import compress_jsonl
from shared_core.common.runs import UpstreamError, write_run_card

ROW = {"paper_id": "x", "sample_index": 0, "batch_index": 0, "batch_seed": 1, "text": "A. B", "finish_reason": "stop",
       "n_tokens": 3, "token_ids": [1, 2, 3], "token_logp": [-0.5, -1.0, -0.25], "end_logp": -0.125}
OTHER_FORMAT = {"paper_id": "x", "texts": ["A. B", "C. D"], "finish": ["stop", "stop"], "n_tokens": [3, 3]}


def _run(step, name, status="complete", rows=(ROW,), compress=False):
    d = runs_dir(step) / name
    d.mkdir(parents=True)
    if rows is not None:
        (d / SAMPLES_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        if compress:
            compress_jsonl(d / SAMPLES_FILE)
    write_run_card(d, status=status)
    return f"{step}/{name}"


def test_a_complete_sample_run_is_read_plain_or_compressed():
    assert list(iter_samples(_run("sample", "plain"))) == [ROW]
    assert list(iter_samples(_run("sample", "packed", compress=True))) == [ROW]


@pytest.mark.parametrize("ref", [lambda: _run("greedy", "other-step"), lambda: _run("sample", "half", status="started"),
                                 lambda: _run("sample", "no-file", rows=None)])
def test_a_wrong_upstream_is_refused(ref):
    with pytest.raises(UpstreamError):
        list(iter_samples(ref()))


def test_a_row_in_another_format_is_refused():
    with pytest.raises(RowSchemaError):
        list(iter_samples(_run("sample", "converted", rows=(OTHER_FORMAT,))))
