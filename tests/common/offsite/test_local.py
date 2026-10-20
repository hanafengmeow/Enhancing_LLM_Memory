"""What of a run lives only in this clone (elm.common.offsite.local), and the packing of an unfinished run folder."""

import pytest

from elm.common.offsite import local
from elm.common.offsite.manifest import FILE, SNAPSHOT
from tests.common.offsite.conftest import make_run


def test_a_complete_run_gives_its_ignored_and_untracked_files_only(clone):
    d = make_run(clone, "vectors/caa/full_knr", files={"vectors_mean.pt": "v", "diffs_c1.pt": "big"})
    (d / "candidate_logp.jsonl").write_text("too big for GitHub")          # untracked, not ignored
    (d / ".x.host.1.tmp").write_text("left by a killed write")
    objs = local.objects_of_run("vectors/caa/full_knr")
    assert [(o.kind, o.path) for o in objs] == [
        (FILE, "data/runs/vectors/caa/full_knr/candidate_logp.jsonl"),
        (FILE, "data/runs/vectors/caa/full_knr/diffs_c1.pt")]


def test_a_complete_run_wholly_in_git_gives_nothing(clone):
    make_run(clone, "label/run", files={"labels.csv": "x"})
    assert local.objects_of_run("label/run") == []


def test_an_unfinished_folder_is_one_snapshot_unless_git_holds_it_whole(clone):
    make_run(clone, "filter/old_partial", status="partial", files={"rows.jsonl": "1\n"})       # committed whole
    make_run(clone, "steer/full2_knr.shard1of4", status="started", files={"answers.jsonl": "1\n"}, commit=False)
    assert [(o.kind, o.path) for o in local.objects_of_run("steer/full2_knr.shard1of4")] == [
        (SNAPSHOT, "data/runs/steer/full2_knr.shard1of4")]
    assert local.objects_of_run("filter/old_partial") == []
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
