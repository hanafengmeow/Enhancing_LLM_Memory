"""shared_core.common.tagged_runs (from starts_choice/tests/common/test_tagged_runs.py, 2026-12-14): a step's runs of
one tag split into complete and other, the exact tag and model only; the one complete run of a tag, none or two
refused."""

import json

import pytest

from shared_core.common.runs import UpstreamError
from shared_core.common.tagged_runs import run_of_tag, runs_of_tag


def _run(root, step, name, status="complete"):
    d = root / "data" / "runs" / step / name
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"run_id": name, "status": status, "settings": {}}))
    return d


def test_the_runs_of_a_tag_are_split_into_complete_and_other(core_data_root):
    root = core_data_root
    assert runs_of_tag("judge", "qwen3-32b", "x") == ([], [])                       # no folder of the step at all
    a, b = _run(root, "judge", "2026-11-30_qwen3-32b_x"), _run(root, "judge", "2026-12-02_qwen3-32b_x")
    started = _run(root, "judge", "2026-12-01_qwen3-32b_x", status="started")
    _run(root, "judge", "2026-11-30_qwen3-32b_x-smoke5"), _run(root, "judge", "2026-11-30_other_x")
    _run(root, "answer", "2026-11-30_qwen3-32b_x")
    bare = root / "data" / "runs" / "judge" / "2026-12-03_qwen3-32b_x"
    bare.mkdir()                                                                     # a folder without a run card
    (root / "data" / "runs" / "judge" / "2026-12-04_qwen3-32b_x").write_text("a file, no run")
    assert runs_of_tag("judge", "qwen3-32b", "x") == ([a, b], [started, bare])
    assert runs_of_tag("judge", "qwen3-32b", "x-smoke5")[0][0].name == "2026-11-30_qwen3-32b_x-smoke5"
    assert [p.parent.name for p in runs_of_tag("answer", "qwen3-32b", "x")[0]] == ["answer"]


def test_the_one_run_of_a_tag_whatever_its_date(core_data_root):
    root = core_data_root
    with pytest.raises(UpstreamError, match="0 complete runs tagged x under lists/ of model qwen3-32b"):
        run_of_tag("lists", "qwen3-32b", "x")
    first = _run(root, "lists", "2026-12-01_qwen3-32b_x")
    _run(root, "lists", "2026-12-01_qwen3-32b_x-v2")                                 # another tag
    _run(root, "lists", "2026-12-01_qwen2.5-72b_x")                                  # another model
    assert run_of_tag("lists", "qwen3-32b", "x") == first
    _run(root, "lists", "2026-12-02_qwen3-32b_x")
    both = "2 complete runs tagged x .*2026-12-01_qwen3-32b_x, lists/2026-12-02_qwen3-32b_x"
    with pytest.raises(UpstreamError, match=both):
        run_of_tag("lists", "qwen3-32b", "x")
