"""What is backed up (shared_core.common.offsite.local): a run folder whole, files in git included, as files when the run is
complete and as one snapshot otherwise; the parts of <experiment>/data/ that git holds (files for the copied inputs,
a snapshot for the files directly in it); and the packing of a snapshot, which never replaces a file when unpacked."""

import pytest

from shared_core.common.offsite import local  # noqa: E402
from shared_core.common.offsite.manifest import FILE, SNAPSHOT  # noqa: E402
from shared_core.common.upstream import write_not_in_git  # noqa: E402
from core.tests.common.conftest import EXP, RUNS
from core.tests.common.offsite.conftest import make_run


def test_a_complete_run_gives_every_file_in_git_or_not(clone):
    d = make_run(clone, "vectors/caa/full_knr", files={"vectors_mean.pt": "v", "diffs_c1.pt": "big"})
    (d / ".x.host.1.tmp").write_text("left by a killed write")
    (d / "__pycache__").mkdir()
    (d / "__pycache__" / "m.pyc").write_text("x")
    objs = local.objects_of_run("vectors/caa/full_knr")
    assert [(o.kind, o.path) for o in objs] == [
        (FILE, f"{RUNS}/vectors/caa/full_knr/diffs_c1.pt"),          # git-ignored
        (FILE, f"{RUNS}/vectors/caa/full_knr/run.json"),             # in git
        (FILE, f"{RUNS}/vectors/caa/full_knr/vectors_mean.pt")]


def test_a_complete_run_missing_a_file_that_is_not_in_git_is_refused(clone):
    d = make_run(clone, "gap/full", files={"bin_table.csv": "x"})
    write_not_in_git(d, [("candidate_logp.jsonl", 160_000_000)])
    with pytest.raises(ValueError, match="candidate_logp.jsonl.*back this run up where it was made"):
        local.objects_of_run("gap/full")


def test_any_run_that_is_not_complete_is_one_snapshot(clone):
    make_run(clone, "filter/old_partial", status="partial", files={"rows.jsonl": "1\n"})
    make_run(clone, "steer/full2_knr.shard1of4", status="started", files={"answers.jsonl": "1\n"}, commit=False)
    assert [(o.kind, o.path) for o in local.objects_of_run("steer/full2_knr.shard1of4")] == [
        (SNAPSHOT, f"{RUNS}/steer/full2_knr.shard1of4")]
    assert [o.kind for o in local.objects_of_run("filter/old_partial")] == [SNAPSHOT]
    with pytest.raises(ValueError, match="no run folder"):
        local.objects_of_run("steer/none")


def test_a_snapshot_packs_to_the_same_bytes_and_unpacks_without_replacing(clone, tmp_dir):
    d = make_run(clone, "steer/s.shard1of4", status="started", files={"answers.jsonl": "1\n2\n"}, commit=False)
    a = local.pack(local.run_files(d), tmp_dir / "a.tar.gz")
    b = local.pack(local.run_files(d), tmp_dir / "b.tar.gz")
    assert a.read_bytes() == b.read_bytes()
    out = tmp_dir / "elsewhere"
    (out / f"{RUNS}/steer/s.shard1of4").mkdir(parents=True)
    (out / f"{RUNS}/steer/s.shard1of4/run.json").write_text("mine")
    extracted, here = local.unpack(a, out)
    assert extracted == [f"{RUNS}/steer/s.shard1of4/answers.jsonl"] and here == [f"{RUNS}/steer/s.shard1of4/run.json"]
    assert (out / f"{RUNS}/steer/s.shard1of4/answers.jsonl").read_text() == "1\n2\n"
    assert (out / f"{RUNS}/steer/s.shard1of4/run.json").read_text() == "mine"


@pytest.mark.parametrize("member", ["src/elm/x.py", "data/runs/filter/y/run.json"])   # code; CAA's data/
def test_a_snapshot_with_members_outside_the_experiment_s_data_is_refused(tmp_dir, member):
    import tarfile
    bad = tmp_dir / "bad.tar.gz"
    (tmp_dir / "x").write_text("x")
    with tarfile.open(bad, "w:gz") as t:
        t.add(tmp_dir / "x", arcname=member)
    with pytest.raises(ValueError, match=f"outside {EXP}/data/"):
        local.unpack(bad, tmp_dir / "out")
    assert not (tmp_dir / "out" / member).exists()


def make_data(clone):
    from core.tests.common.conftest import sh
    for rel, text in {f"{EXP}/data/README.md": "readme", f"{EXP}/data/notes.csv": "n",
                      f"{EXP}/data/inputs/papers_9108.csv": "p", f"{EXP}/data/inputs/manifest.csv": "m",
                      "data/INDEX.md": "# runs", "data/prepared/papers.csv": "CAA's"}.items():   # the last two: CAA's
        (clone / rel).parent.mkdir(parents=True, exist_ok=True)
        (clone / rel).write_text(text)
    sh(clone, "add", "data", f"{EXP}/data")
    sh(clone, "commit", "-q", "-m", "data")
    (clone / f"{EXP}/data/inputs/scratch.csv").write_text("not in git")


def test_the_parts_of_data_that_git_holds_are_targets(clone):
    make_data(clone)
    assert local.data_targets() == [f"{EXP}/data/_top", f"{EXP}/data/inputs"]
    top = local.objects_of(f"{EXP}/data/_top")
    assert [(o.kind, o.path) for o in top] == [(SNAPSHOT, f"{EXP}/data/_top")]
    assert [local.repo_path(f) for f in top[0].files] == [f"{EXP}/data/README.md", f"{EXP}/data/notes.csv"]
    assert [(o.kind, o.path) for o in local.objects_of(f"{EXP}/data/inputs")] == [
        (FILE, f"{EXP}/data/inputs/manifest.csv"), (FILE, f"{EXP}/data/inputs/papers_9108.csv")]
    with pytest.raises(ValueError, match="not a part of"):
        local.objects_of(f"{EXP}/data/cache")
