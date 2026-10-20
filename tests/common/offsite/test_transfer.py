"""The backup and the fetch (elm.common.offsite.transfer), with a fake Hugging Face store: what is uploaded once (one
commit per run) and listed, what is skipped, excluded or refused, and that a fetch puts each object back where the
code reads it, checked, without ever replacing a file that is here."""

import pytest

from elm.common.files import sha256_file
from elm.common.offsite import manifest as mf
from elm.common.offsite import transfer
from tests.common.offsite.conftest import make_run, remove

DAY = "2026-10-20"
DIFFS = "data/runs/vectors/caa/full_knr/diffs_c1.pt"
MEAN = "data/runs/vectors/caa/full_knr/vectors_mean.pt"
CARD = "data/runs/vectors/caa/full_knr/run.json"
SHARD = "data/runs/steer/full2_knr.shard1of4"


@pytest.fixture()
def runs(clone):
    make_run(clone, "vectors/caa/full_knr", files={"vectors_mean.pt": "v", "diffs_c1.pt": "differences"})
    make_run(clone, "steer/full2_knr.shard1of4", status="started", files={"answers.jsonl": "1\n"}, commit=False)
    return clone


def back_up(store, tmp_dir, refs=("vectors/caa/full_knr", "steer/full2_knr.shard1of4"), day=DAY):
    return transfer.backup(list(refs), store, day, transfer.manifest_file(), tmp_dir / "scratch", log=lambda *_: None)


def test_a_backup_uploads_each_object_once_and_lists_it(runs, store, tmp_dir):
    out = back_up(store, tmp_dir)
    assert out["uploaded"] == [DIFFS, CARD, MEAN, f"snapshots/{DAY}/{SHARD}.tar.gz"]
    assert len(store.commits) == 2                                        # one commit per run
    rows = mf.read(transfer.manifest_file())
    assert [(e.kind, e.path) for e in rows] == [(mf.FILE, DIFFS), (mf.FILE, CARD), (mf.FILE, MEAN), (mf.SNAPSHOT, SHARD)]
    assert rows[0].sha256 == sha256_file(runs / DIFFS)
    assert not list((tmp_dir / "scratch").glob("*.tar.gz"))               # the packed snapshot is removed
    again = back_up(store, tmp_dir)
    assert again["uploaded"] == [] and len(again["skipped"]) == 4 and len(store.commits) == 2


def test_every_run_minus_the_excluded_ones(runs):
    make_run(runs, "vectors/caa/2026-10-15_qwen3-32b_v3_pilot_b", files={"diffs_c1.pt": "pilot"})
    assert transfer.refs_of(None, ["vectors/caa/*_v3_pilot_*"]) == ["steer/full2_knr.shard1of4", "vectors/caa/full_knr"]
    assert transfer.refs_of(["vectors/caa/full_knr"]) == ["vectors/caa/full_knr"]


def test_an_object_on_hugging_face_but_not_listed_is_refused(runs, store, tmp_dir):
    store.files[DIFFS] = b"something else"
    with pytest.raises(mf.ManifestError, match="not in"):
        back_up(store, tmp_dir, refs=["vectors/caa/full_knr"])
    assert store.uploads == []


def test_a_fetch_puts_files_and_the_newest_snapshot_back(runs, store, tmp_dir):
    back_up(store, tmp_dir)
    (runs / SHARD / "answers.jsonl").write_text("1\n2\n")
    back_up(store, tmp_dir, refs=["steer/full2_knr.shard1of4"], day="2026-10-21")
    remove(runs / DIFFS)
    remove(runs / SHARD)
    remove(runs / CARD)
    remove(runs / MEAN)
    out = transfer.fetch(None, store, transfer.manifest_file(), tmp_dir / "dl", log=lambda *_: None)
    assert out["fetched"] == [DIFFS, CARD, MEAN, SHARD]
    assert (runs / DIFFS).read_text() == "differences"
    assert (runs / SHARD / "answers.jsonl").read_text() == "1\n2\n"                     # the 10-21 snapshot


def test_a_fetch_never_replaces_a_file_here(runs, store, tmp_dir):
    back_up(store, tmp_dir, refs=["vectors/caa/full_knr"])
    out = transfer.fetch(["vectors/caa/full_knr"], store, transfer.manifest_file(), tmp_dir / "dl", log=lambda *_: None)
    assert out["here"] == [DIFFS, CARD, MEAN]
    (runs / DIFFS).write_text("changed here")
    out = transfer.fetch(["vectors/caa/full_knr"], store, transfer.manifest_file(), tmp_dir / "dl", log=lambda *_: None)
    assert out["differs"] == [DIFFS] and (runs / DIFFS).read_text() == "changed here"
    assert out["here"] == [CARD, MEAN]


def test_a_download_that_does_not_match_is_not_placed(runs, store, tmp_dir):
    back_up(store, tmp_dir, refs=["vectors/caa/full_knr"])
    remove(runs / DIFFS)
    store.files[DIFFS] = b"corrupted"
    with pytest.raises(mf.ManifestError, match="does not match"):
        transfer.fetch(["vectors/caa/full_knr"], store, transfer.manifest_file(), tmp_dir / "dl", log=lambda *_: None)
    assert not (runs / DIFFS).exists()


def test_a_run_with_nothing_backed_up_is_named(runs, store, tmp_dir):
    with pytest.raises(ValueError, match="nothing of this run"):
        transfer.fetch(["label/none"], store, transfer.manifest_file(), tmp_dir / "dl", log=lambda *_: None)


def test_the_manifest_is_committed_with_its_own_message(runs, store, tmp_dir):
    from tests.common.conftest import sh
    back_up(store, tmp_dir, refs=["vectors/caa/full_knr"])
    committed, pushed = transfer.commit_manifest(transfer.manifest_file(), ["vectors/caa/full_knr"])
    assert committed and not pushed                                       # no remote in this clone
    assert sh(runs, "log", "-1", "--format=%s").startswith("Offsite backup: vectors/caa/full_knr")
    assert sh(runs, "status", "--porcelain", "--", "data/offsite.csv") == ""
