"""What is backed up (elm.common.offsite.local): a run folder whole, files in git included, as files when the run is
complete and as one snapshot otherwise; the parts of data/ that git holds (files for what never changes, a snapshot
for what may); and the packing of a snapshot, which never replaces a file when unpacked."""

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


def test_a_snapshot_packs_to_the_same_bytes_and_unpacks_without_replacing(clone, tmp_dir):
    d = make_run(clone, "steer/s.shard1of4", status="started", files={"answers.jsonl": "1\n2\n"}, commit=False)
    a = local.pack(local.run_files(d), tmp_dir / "a.tar.gz")
    b = local.pack(local.run_files(d), tmp_dir / "b.tar.gz")
    assert a.read_bytes() == b.read_bytes()
    out = tmp_dir / "elsewhere"
    (out / "data/runs/steer/s.shard1of4").mkdir(parents=True)
    (out / "data/runs/steer/s.shard1of4/run.json").write_text("mine")
    extracted, here = local.unpack(a, out)
    assert extracted == ["data/runs/steer/s.shard1of4/answers.jsonl"] and here == ["data/runs/steer/s.shard1of4/run.json"]
    assert (out / "data/runs/steer/s.shard1of4/answers.jsonl").read_text() == "1\n2\n"
    assert (out / "data/runs/steer/s.shard1of4/run.json").read_text() == "mine"


def test_a_snapshot_with_members_outside_data_runs_is_refused(tmp_dir):
    import tarfile
    bad = tmp_dir / "bad.tar.gz"
    (tmp_dir / "x").write_text("x")
    with tarfile.open(bad, "w:gz") as t:
        t.add(tmp_dir / "x", arcname="src/elm/x.py")
    with pytest.raises(ValueError, match="outside data/"):
        local.unpack(bad, tmp_dir / "out")


def make_data(clone):
    from tests.common.conftest import sh
    for rel, text in {"data/INDEX.md": "# runs", "data/README.md": "readme", "data/external/release.csv": "r",
                      "data/prepared/papers.csv": "p", "data/prepared/coauthors.jsonl.gz": "gz",
                      "data/splits/v3/split.csv": "s", "data/splits/v3/card.json": "{}"}.items():
        (clone / rel).parent.mkdir(parents=True, exist_ok=True)
        (clone / rel).write_text(text)
    sh(clone, "add", "data")
    sh(clone, "commit", "-q", "-m", "data")
    (clone / "data/prepared/coauthors.jsonl").write_text("unpacked copy, not in git")


def test_the_parts_of_data_that_git_holds_are_targets(clone):
    make_data(clone)
    assert local.data_targets() == ["data/_top", "data/external", "data/prepared", "data/splits/v3"]
    top = local.objects_of("data/_top")
    assert [(o.kind, o.path) for o in top] == [(SNAPSHOT, "data/_top")]
    assert [local.repo_path(f) for f in top[0].files] == ["data/INDEX.md", "data/README.md"]
    prepared = local.objects_of("data/prepared")[0]
    assert [local.repo_path(f) for f in prepared.files] == ["data/prepared/coauthors.jsonl.gz", "data/prepared/papers.csv"]
    assert [(o.kind, o.path) for o in local.objects_of("data/splits/v3")] == [
        (FILE, "data/splits/v3/card.json"), (FILE, "data/splits/v3/split.csv")]
    assert [o.path for o in local.objects_of("data/external")] == ["data/external/release.csv"]
    with pytest.raises(ValueError, match="not a part of data"):
        local.objects_of("data/cache")
