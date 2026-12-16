"""The shards of a step's runs found by their tag (the tag helpers themselves are the core's: shared_core.common.tagged_runs, tested in core/tests)."""

import json

import pytest

from shared_core.common.runs import UpstreamError

from shared_core.common.tagged_runs import run_of_tag, runs_of_tag

from starts_choice.common.tagged_runs import shard_runs, shard_tag


def test_the_runs_of_a_tag_are_split_into_complete_and_other(data_root):
    def run(step, name, status="complete"):
        d = data_root / "data" / "runs" / step / name
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"run_id": name, "status": status, "settings": {}}))
        return d
    assert runs_of_tag("judge", "qwen3-32b", "x") == ([], [])                       # no folder of the step at all
    a, b = run("judge", "2026-11-30_qwen3-32b_x"), run("judge", "2026-12-02_qwen3-32b_x")
    started = run("judge", "2026-12-01_qwen3-32b_x", status="started")
    run("judge", "2026-11-30_qwen3-32b_x-smoke5"), run("judge", "2026-11-30_other_x"), run("answer", "2026-11-30_qwen3-32b_x")
    bare = data_root / "data" / "runs" / "judge" / "2026-12-03_qwen3-32b_x"
    bare.mkdir()                                                                     # a folder without a run card
    (data_root / "data" / "runs" / "judge" / "2026-12-04_qwen3-32b_x").write_text("a file, no run")
    assert runs_of_tag("judge", "qwen3-32b", "x") == ([a, b], [started, bare])
    assert runs_of_tag("judge", "qwen3-32b", "x-smoke5")[0][0].name == "2026-11-30_qwen3-32b_x-smoke5"
    assert [p.parent.name for p in runs_of_tag("answer", "qwen3-32b", "x")[0]] == ["answer"]


def test_the_one_run_of_a_tag_and_the_runs_of_its_shards(data_root):
    """What a later step asks for: the one complete run of a tag (none or two are refused), and the complete run of
    each shard ``<tag>-s<i>of<n>`` (a shard missing or incomplete is refused; of two complete runs of a shard the earlier is read, the later
    listed as ignored)."""
    def run(step, name, status="complete"):
        d = data_root / "data" / "runs" / step / name
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"run_id": name, "status": status, "settings": {}}))
        return d
    assert shard_tag("test-v3", (2, 4)) == "test-v3-s2of4" and shard_tag("test-v3", None) == "test-v3"
    with pytest.raises(UpstreamError, match="0 complete runs tagged x under lists/"):
        run_of_tag("lists", "qwen3-32b", "x")
    first = run("lists", "2026-12-01_qwen3-32b_x")
    assert run_of_tag("lists", "qwen3-32b", "x") == first
    run("lists", "2026-12-02_qwen3-32b_x")
    with pytest.raises(UpstreamError, match="2 complete runs tagged x .*2026-12-01_qwen3-32b_x, lists/2026-12-02_qwen3-32b_x"):
        run_of_tag("lists", "qwen3-32b", "x")
    with pytest.raises(UpstreamError, match="shard 1 of 2 is missing: no run tagged c-s1of2 under choose/"):
        shard_runs("choose", "c", 2, "qwen3-32b")
    a, old = run("choose", "2026-12-02_qwen3-32b_c-s1of2"), run("choose", "2026-12-01_qwen3-32b_c-s1of2", status="started")
    run("choose", "2026-12-01_qwen3-32b_c-s2of2", status="started")
    with pytest.raises(UpstreamError, match="shard 2 of 2 is incomplete: choose/2026-12-01_qwen3-32b_c-s2of2"):
        shard_runs("choose", "c", 2, "qwen3-32b")
    b = run("choose", "2026-12-02_qwen3-32b_c-s2of2")
    assert shard_runs("choose", "c", 2, "qwen3-32b") == ([a, b], ["choose/2026-12-01_qwen3-32b_c-s1of2", "choose/2026-12-01_qwen3-32b_c-s2of2"])
    run("choose", "2026-12-03_qwen3-32b_c-s2of2")                 # the same shard complete again, later: the earlier is read
    assert shard_runs("choose", "c", 2, "qwen3-32b") == ([a, b], ["choose/2026-12-01_qwen3-32b_c-s1of2", "choose/2026-12-03_qwen3-32b_c-s2of2",
                                                                  "choose/2026-12-01_qwen3-32b_c-s2of2"])
    run("choose", "2026-12-01_qwen3-32b_c-s1of2b")                  # another tag, never a shard of c
    whole = run("choose", "2026-12-01_qwen3-32b_w")
    assert shard_runs("choose", "w", 1, "qwen3-32b") == ([whole], []) and old.exists()


def test_named_shards_are_found_alone_and_smoke_folders_are_never_shards(data_root):
    """A reader that names the shards it reads (``only``) gets those, in its order, and no other shard is looked at.
    The cluster's folders (2026-12-14): a shard under two dates, one started and one complete, is the complete one; a
    smoke run of another total (-s215of455) or of a longer tag (-p2, -cap512) is never a shard of the run."""
    def run(name, status="complete"):
        d = data_root / "data" / "runs" / "choose" / name
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"run_id": name, "status": status, "settings": {}}))
        return d
    one, three = run("2026-12-09_qwen2.5-72b_n-s1of4"), run("2026-12-10_qwen2.5-72b_n-s3of4")
    started = run("2026-12-09_qwen2.5-72b_n-s3of4", status="started")
    run("2026-12-09_qwen2.5-72b_n-s2of455"), run("2026-12-09_qwen2.5-72b_n-p2-s2of4"), run("2026-12-09_qwen2.5-72b_n-cap512-s4of4")
    run("2026-12-09_qwen3-32b_n-s2of4")                                           # another model's shard 2
    assert shard_runs("choose", "n", 4, "qwen2.5-72b", only=[3, 1]) == ([three, one], [f"choose/{started.name}"])
    with pytest.raises(UpstreamError, match="shard 2 of 4 is missing: no run tagged n-s2of4 under choose/"):
        shard_runs("choose", "n", 4, "qwen2.5-72b")                               # all four: 2 and 4 exist only as smoke folders
    with pytest.raises(UpstreamError, match="shard 4 of 4 is missing"):
        shard_runs("choose", "n", 4, "qwen2.5-72b", only=[1, 4])
    for bad in ([], [1, 1], [0], [5], [True], ["1"]):
        with pytest.raises(ValueError, match="different numbers of 1..4"):
            shard_runs("choose", "n", 4, "qwen2.5-72b", only=bad)
