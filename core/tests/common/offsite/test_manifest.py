"""data/offsite.csv (shared_core.common.offsite.manifest): where each kind of object goes on Hugging Face, the round trip of
the file, and the rule that an uploaded object is never replaced."""

import pytest

from shared_core.common.offsite import manifest as mf  # noqa: E402

DIFFS = "data/runs/vectors/caa/2026-10-18_qwen3-32b_full_knr/diffs_c1.pt"
SHARD = "data/runs/steer/2026-10-18_qwen3-32b_full2_knr.shard1of4"


def entry(path=DIFFS, kind=mf.FILE, sha="a" * 64, date="2026-10-20"):
    return mf.Entry(path, kind, 10, sha, mf.hf_path_of(path, kind, date, "snapshots"), date)


def test_a_file_keeps_its_repository_path_and_a_snapshot_goes_under_its_date():
    assert mf.hf_path_of(DIFFS, mf.FILE, "2026-10-20", "snapshots") == DIFFS
    assert mf.hf_path_of(SHARD, mf.SNAPSHOT, "2026-10-20", "snapshots") == f"snapshots/2026-10-20/{SHARD}.tar.gz"
    with pytest.raises(mf.ManifestError):
        mf.hf_path_of(DIFFS, "folder", "2026-10-20", "snapshots")


def test_the_manifest_round_trips_sorted_and_a_missing_one_is_empty(tmp_dir):
    f = tmp_dir / "offsite.csv"
    assert mf.read(f) == []
    rows = [entry(SHARD, mf.SNAPSHOT), entry()]
    mf.write(f, rows)
    assert f.read_text().splitlines()[0] == ",".join(mf.COLUMNS)
    assert mf.read(f) == sorted(rows, key=lambda e: e.hf_path)


def test_a_malformed_manifest_is_refused(tmp_dir):
    f = tmp_dir / "offsite.csv"
    f.write_text("path,kind\nx,file\n")
    with pytest.raises(mf.ManifestError, match="columns"):
        mf.read(f)
    mf.write(f, [entry(), entry()])                       # the same hf_path twice
    with pytest.raises(mf.ManifestError, match="twice"):
        mf.read(f)


def test_the_same_object_is_skipped_and_another_sha256_at_a_listed_path_is_refused():
    rows, added = mf.add([], entry())
    assert added
    rows, added = mf.add(rows, entry())
    assert not added and len(rows) == 1
    with pytest.raises(mf.ManifestError, match="finished run's file changed"):
        mf.add(rows, entry(sha="b" * 64))
    rows, _ = mf.add(rows, entry(SHARD, mf.SNAPSHOT))
    with pytest.raises(mf.ManifestError, match="another day"):
        mf.add(rows, entry(SHARD, mf.SNAPSHOT, sha="c" * 64))
    assert len(mf.add(rows, entry(SHARD, mf.SNAPSHOT, date="2026-10-21"))[0]) == 3   # a new day, a new snapshot


def test_merge_keeps_the_rows_of_both_lists_and_refuses_a_disagreement():
    """Written before every manifest write (transfer.write_manifest): the union with what another backup wrote
    meanwhile; one hf_path with two sha256 is refused, so neither list is written over the other."""
    mine, theirs = [entry(), entry(SHARD, mf.SNAPSHOT)], [entry(), entry(SHARD + "0", mf.SNAPSHOT, sha="d" * 64)]
    merged = mf.merge(mine, theirs)
    assert [e.hf_path for e in merged] == [e.hf_path for e in theirs] + [mine[1].hf_path] and len(merged) == 3
    assert mf.merge([], theirs) == theirs and mf.merge(mine, []) == mine
    with pytest.raises(mf.ManifestError, match="two backups disagree"):
        mf.merge(mine, [entry(sha="b" * 64)])


def test_the_rows_of_a_run_are_its_files_and_snapshots_only():
    rows = [entry(), entry(SHARD, mf.SNAPSHOT), entry(SHARD + "0", mf.SNAPSHOT)]
    assert mf.of_run(rows, SHARD) == [rows[1]]
    assert mf.of_run(rows, "data/runs/vectors/caa/2026-10-18_qwen3-32b_full_knr/") == [rows[0]]
