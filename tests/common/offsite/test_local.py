"""What of a run is backed up (elm.common.offsite.local): the whole folder, files in git included, as files when the
run is complete and as one snapshot otherwise; and the packing of a snapshot."""

import pytest

from elm.common.offsite import local
from elm.common.offsite.manifest import FILE, SNAPSHOT
from elm.common.upstream import write_not_in_git
from tests.common.offsite.conftest import make_run


def test_a_complete_run_gives_every_file_in_git_or_not(clone):
    d = make_run(clone, "vectors/caa/full_knr", files={"vectors_mean.pt": "v", "diffs_c1.pt": "big"})
    (d / ".x.host.1.tmp").write_text("left by a killed write")
    (d / "__pycache__").mkdir()
    (d / "__pycache__" / "m.pyc").write_text("x")
    objs = local.objects_of_run("vectors/caa/full_knr")
    assert [(o.kind, o.path) for o in objs] == [
        (FILE, "data/runs/vectors/caa/full_knr/diffs_c1.pt"),          # git-ignored
        (FILE, "data/runs/vectors/caa/full_knr/run.json"),             # in git
        (FILE, "data/runs/vectors/caa/full_knr/vectors_mean.pt")]


def test_a_complete_run_missing_a_file_that_is_not_in_git_is_refused(clone):
    d = make_run(clone, "gap/full", files={"bin_table.csv": "x"})
    write_not_in_git(d, [("candidate_logp.jsonl", 160_000_000)])
    with pytest.raises(ValueError, match="candidate_logp.jsonl.*back this run up where it was made"):
        local.objects_of_run("gap/full")


def test_any_run_that_is_not_complete_is_one_snapshot(clone):
    make_run(clone, "filter/old_partial", status="partial", files={"rows.jsonl": "1\n"})
    make_run(clone, "steer/full2_knr.shard1of4", status="started", files={"answers.jsonl": "1\n"}, commit=False)
    assert [(o.kind, o.path) for o in local.objects_of_run("steer/full2_knr.shard1of4")] == [
        (SNAPSHOT, "data/runs/steer/full2_knr.shard1of4")]
    assert [o.kind for o in local.objects_of_run("filter/old_partial")] == [SNAPSHOT]
    with pytest.raises(ValueError, match="no run folder"):
        local.objects_of_run("steer/none")


def test_a_snapshot_packs_to_the_same_bytes_and_unpacks_where_it_was(clone, tmp_dir):
    d = make_run(clone, "steer/s.shard1of4", status="started", files={"answers.jsonl": "1\n2\n"}, commit=False)
    a = local.pack(d, tmp_dir / "a.tar.gz")
    b = local.pack(d, tmp_dir / "b.tar.gz")
    assert a.read_bytes() == b.read_bytes()
    out = tmp_dir / "elsewhere"
    names = local.unpack(a, out)
    assert "data/runs/steer/s.shard1of4/answers.jsonl" in names
    assert (out / "data/runs/steer/s.shard1of4/answers.jsonl").read_text() == "1\n2\n"


def test_a_snapshot_with_members_outside_data_runs_is_refused(tmp_dir):
    import tarfile
    bad = tmp_dir / "bad.tar.gz"
    (tmp_dir / "x").write_text("x")
    with tarfile.open(bad, "w:gz") as t:
        t.add(tmp_dir / "x", arcname="src/elm/x.py")
    with pytest.raises(ValueError, match="outside data/runs"):
        local.unpack(bad, tmp_dir / "out")
