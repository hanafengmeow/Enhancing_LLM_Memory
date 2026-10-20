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
    assert transfer.refs_of(None, ["vectors/caa/*_v3_pilot_*", "data/*"]) == ["vectors/caa/full_knr"]   # complete runs only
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
    with pytest.raises(ValueError, match="nothing of it"):
        transfer.fetch(["label/none"], store, transfer.manifest_file(), tmp_dir / "dl", log=lambda *_: None)


def test_the_manifest_is_committed_with_its_own_message(runs, store, tmp_dir):
    from tests.common.conftest import sh
    back_up(store, tmp_dir, refs=["vectors/caa/full_knr"])
    committed, pushed = transfer.commit_manifest(transfer.manifest_file(), ["vectors/caa/full_knr"])
    assert committed and not pushed                                       # no remote in this clone
    assert sh(runs, "log", "-1", "--format=%s").startswith("Offsite backup: vectors/caa/full_knr")
    assert sh(runs, "status", "--porcelain", "--", "data/offsite.csv") == ""


def test_the_rest_of_data_goes_up_and_only_missing_files_come_back(runs, store, tmp_dir):
    from tests.common.offsite.test_local import make_data
    make_data(runs)
    out = back_up(store, tmp_dir, refs=["data/_top", "data/prepared", "data/splits/v3"])
    assert out["uploaded"] == [f"snapshots/{DAY}/data/_top.tar.gz", f"snapshots/{DAY}/data/prepared.tar.gz",
                               "data/splits/v3/card.json", "data/splits/v3/split.csv"]
    assert transfer.refs_of(None)[-4:] == ["data/_top", "data/external", "data/prepared", "data/splits/v3"]
    (runs / "data/INDEX.md").write_text("changed here")
    remove(runs / "data/README.md")
    out = transfer.fetch(["data/_top"], store, transfer.manifest_file(), tmp_dir / "dl", log=lambda *_: None)
    assert out["fetched"] == ["data/_top"]
    assert (runs / "data/INDEX.md").read_text() == "changed here"              # never replaced
    assert (runs / "data/README.md").read_text() == "readme"


def test_a_snapshot_that_changed_since_today_waits_for_the_next_day_and_the_rest_goes_on(runs, store, tmp_dir):
    back_up(store, tmp_dir, refs=["steer/full2_knr.shard1of4"])
    (runs / SHARD / "answers.jsonl").write_text("1\n2\n")
    out = back_up(store, tmp_dir)
    assert out["skipped"] == [f"snapshots/{DAY}/{SHARD}.tar.gz"] and DIFFS in out["uploaded"]
    assert back_up(store, tmp_dir, refs=["steer/full2_knr.shard1of4"], day="2026-10-21")["uploaded"]


def test_a_job_s_runs_file_backs_up_its_complete_runs_only(runs, store, tmp_dir, monkeypatch):
    """The backup job submit.sh queues after a GPU job: the runs that job listed, the complete ones only (user,
    2026-10-20: no snapshot while a run is written); a missing list (the job died before writing one) backs up nothing."""
    monkeypatch.setattr(transfer, "default_store", lambda: store)
    runs_file = tmp_dir / "runs_4245.txt"
    runs_file.write_text("steer/full2_knr.shard1of4\nvectors/caa/full_knr\n")
    lines = []
    assert transfer.run_backup(None, [], False, True, str(runs_file), log=lines.append) == 0
    assert store.uploads == [DIFFS, CARD, MEAN] and "2 run(s) listed, 1 complete" in lines[0]
    assert transfer.run_backup(None, [], False, True, str(tmp_dir / "runs_none.txt"), log=lines.append) == 0
    assert "nothing to back up" in lines[-1] and len(store.commits) == 1
