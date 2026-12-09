"""The backup and the fetch (shared_core.common.offsite.transfer), with a fake Hugging Face store: what is uploaded once (one
commit per run) and listed, what is skipped, excluded or refused, and that a fetch puts each object back where the
code reads it, checked, without ever replacing a file that is here."""

import contextlib
import json
import os

import pytest

from shared_core.common.files import sha256_file  # noqa: E402
from shared_core.common.offsite import manifest as mf  # noqa: E402
from shared_core.common.offsite import transfer  # noqa: E402
from core.tests.common.conftest import EXP, RUNS
from core.tests.common.offsite.conftest import make_run, remove

DAY = "2026-10-20"
DIFFS = f"{RUNS}/vectors/caa/full_knr/diffs_c1.pt"           # the Hugging Face paths are the repository paths
MEAN = f"{RUNS}/vectors/caa/full_knr/vectors_mean.pt"
CARD = f"{RUNS}/vectors/caa/full_knr/run.json"
SHARD = f"{RUNS}/steer/full2_knr.shard1of4"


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
    assert transfer.refs_of(None, ["vectors/caa/*_v3_pilot_*", f"{EXP}/data/*"]) == ["vectors/caa/full_knr"]   # complete runs only
    assert transfer.refs_of(["vectors/caa/full_knr"]) == ["vectors/caa/full_knr"]


def test_an_object_on_hugging_face_with_the_same_sha256_but_not_listed_is_adopted(runs, store, tmp_dir):
    """A backup killed between its upload and its manifest write leaves the object on Hugging Face and not listed
    (review of 2026-10-21, finding 1): the next backup lists it when the sha256 there equals the local one, uploads
    nothing for it and never writes over it."""
    store.files[DIFFS] = b"differences"                                     # as uploaded by the killed backup
    out = back_up(store, tmp_dir, refs=["vectors/caa/full_knr"])
    assert out["adopted"] == [DIFFS] and out["uploaded"] == [CARD, MEAN] and store.uploads == [CARD, MEAN]
    rows = mf.read(transfer.manifest_file())
    assert [e.path for e in rows] == [DIFFS, CARD, MEAN] and rows[0].sha256 == sha256_file(runs / DIFFS) and rows[0].uploaded == DAY
    again = back_up(store, tmp_dir, refs=["vectors/caa/full_knr"])
    assert again == {"uploaded": [], "adopted": [], "skipped": [DIFFS, CARD, MEAN]}


def test_an_object_on_hugging_face_with_another_sha256_and_not_listed_is_refused(runs, store, tmp_dir):
    store.files[DIFFS] = b"something else"
    with pytest.raises(mf.ManifestError, match="not in .*the copy here differs"):
        back_up(store, tmp_dir, refs=["vectors/caa/full_knr"])
    assert store.uploads == [] and store.files[DIFFS] == b"something else" and not transfer.manifest_file().exists()


def test_rows_another_backup_wrote_meanwhile_are_kept_and_a_disagreement_is_refused(runs, store, tmp_dir, monkeypatch):
    """Two backup jobs at once (review of 2026-10-21, finding 2): the manifest is written after every target, merged
    with what is on disk then (here: a row the other backup wrote during this one's upload), under the clone's lock;
    a path both list with another sha256 is refused and this target's rows are not written."""
    other = mf.Entry(f"{RUNS}/gap/x/candidate_logp.jsonl", mf.FILE, 3, "b" * 64, f"{RUNS}/gap/x/candidate_logp.jsonl", DAY)
    locked, upload = [], store.upload

    def upload_and_write_other(files, message):
        upload(files, message)
        mf.write(transfer.manifest_file(), [*mf.read(transfer.manifest_file()), other])   # the other job's write

    @contextlib.contextmanager
    def lock(repo):
        locked.append(repo)
        with transfer.repo_lock(repo):
            yield
    monkeypatch.setattr(store, "upload", upload_and_write_other)
    out = transfer.backup(["vectors/caa/full_knr"], store, DAY, transfer.manifest_file(), tmp_dir / "scratch", log=lambda *_: None, lock=lock)
    assert out["uploaded"] == [DIFFS, CARD, MEAN] and locked == [transfer.repo(), transfer.manifest_file().parent]   # plan, write
    assert [e.hf_path for e in mf.read(transfer.manifest_file())] == [other.hf_path, DIFFS, CARD, MEAN]
    disagree = mf.Entry(SHARD, mf.SNAPSHOT, 1, "c" * 64, f"snapshots/{DAY}/{SHARD}.tar.gz", DAY)
    monkeypatch.setattr(store, "upload", lambda files, message: (upload(files, message),
                                                                 mf.write(transfer.manifest_file(), [*mf.read(transfer.manifest_file()), disagree])))
    with pytest.raises(mf.ManifestError, match="two backups disagree"):
        back_up(store, tmp_dir, refs=["steer/full2_knr.shard1of4"])
    assert [e.hf_path for e in mf.read(transfer.manifest_file())] == [other.hf_path, DIFFS, CARD, MEAN, disagree.hf_path]


def test_a_second_backup_waits_for_the_first_and_gives_up_after_the_wait(runs, store, tmp_dir, monkeypatch):
    """One backup at a time (review of 2026-10-21, finding 2): the claim offsite-backup is held for the whole
    backup; a second one polls for CLAIM_WAIT_S, then exits BUSY with nothing done; one whose holder ends during
    the wait goes on; the claim is released at the end. The claim is CAA's backup claim (the repository's
    data/cache/claims/offsite-backup.claim.json), so a CAA backup and an experiment's never upload at once."""
    from shared_core.common import claims
    from core.tests.common.test_claims import held_by
    assert transfer.claim_file() == runs / "data" / "cache" / "claims" / "offsite-backup.claim.json"
    monkeypatch.setattr(transfer, "default_store", lambda: store)
    held_by(transfer.claim_file(), pid=os.getppid())                        # the first backup, alive
    monkeypatch.setattr(transfer, "CLAIM_WAIT_S", 0.0)
    lines = []
    assert transfer.run_backup(["vectors/caa/full_knr"], [], False, True, log=lines.append) == transfer.BUSY
    assert "gave up" in lines[-1] and f"pid {os.getppid()}" in lines[-1] and store.uploads == []
    assert not transfer.manifest_file().exists() and json.loads(transfer.claim_file().read_text())["pid"] == os.getppid()
    monkeypatch.setattr(transfer, "CLAIM_WAIT_S", 60.0)
    slept = []

    def first_backup_ends(s):
        slept.append(s)
        transfer.claim_file().unlink()
    monkeypatch.setattr(claims.time, "sleep", first_backup_ends)
    assert transfer.run_backup(["vectors/caa/full_knr"], [], False, True, log=lines.append) == 0
    assert slept == [transfer.CLAIM_STEP_S] and store.uploads == [DIFFS, CARD, MEAN]
    assert not transfer.claim_file().exists() and "waiting up to 60 s" in "".join(lines)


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
    from core.tests.common.conftest import sh
    back_up(store, tmp_dir, refs=["vectors/caa/full_knr"])
    committed, pushed = transfer.commit_manifest(transfer.manifest_file(), ["vectors/caa/full_knr"])
    assert committed and not pushed                                       # no remote in this clone
    assert sh(runs, "log", "-1", "--format=%s") == f"Offsite backup: vectors/caa/full_knr ({EXP}/data/offsite.csv)"
    assert sh(runs, "status", "--porcelain", "--", f"{EXP}/data/offsite.csv") == ""


def test_the_rest_of_data_goes_up_and_only_missing_files_come_back(runs, store, tmp_dir):
    from core.tests.common.offsite.test_local import make_data
    make_data(runs)
    top, inputs = f"{EXP}/data/_top", f"{EXP}/data/inputs"
    out = back_up(store, tmp_dir, refs=[top, inputs])
    assert out["uploaded"] == [f"snapshots/{DAY}/{top}.tar.gz", f"{inputs}/manifest.csv", f"{inputs}/papers_9108.csv"]
    assert transfer.refs_of(None)[-2:] == [top, inputs]
    assert not any(r.startswith("data/") for r in transfer.refs_of(None))       # CAA's data/ is never a target here
    (runs / EXP / "data/README.md").write_text("changed here")
    remove(runs / EXP / "data/notes.csv")
    out = transfer.fetch([top], store, transfer.manifest_file(), tmp_dir / "dl", log=lambda *_: None)
    assert out["fetched"] == [top]
    assert (runs / EXP / "data/README.md").read_text() == "changed here"        # never replaced
    assert (runs / EXP / "data/notes.csv").read_text() == "n"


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
    assert not transfer.claim_file().exists()                                  # released at the end
    assert transfer.run_backup(None, [], False, True, str(tmp_dir / "runs_none.txt"), log=lines.append) == 0
    assert "nothing to back up" in lines[-1] and len(store.commits) == 1


def test_a_rebase_that_removes_a_run_card_never_turns_a_complete_run_into_a_snapshot(runs, store, tmp_dir):
    """2026-12-09 (popqa answer shard17of20): a sync's rebase briefly removed a complete run's tracked run.json while a
    backup checked its targets, and the run went up as a snapshot that the fetch then skipped. The rebase holds the
    clone's publish lock; the backup now checks its targets under the same lock, so it waits for the rebase and sees
    the run complete: its files go up one by one."""
    import threading
    from shared_core.common.git import git_cli
    card = runs / CARD
    held, done = threading.Event(), threading.Event()

    def rebase():                                     # as publish.sync: the lock held while run.json is gone
        with git_cli.repo_lock(runs, step_s=0.05):
            saved = card.read_bytes()
            card.unlink()
            held.set()
            done.wait(0.5)                            # the backup starts meanwhile and must wait for the lock
            card.write_bytes(saved)
    t = threading.Thread(target=rebase)
    t.start()
    held.wait(5)
    try:
        out = transfer.backup(["vectors/caa/full_knr"], store, DAY, transfer.manifest_file(), tmp_dir / "scratch",
                              log=lambda *_: None, lock=lambda repo: git_cli.repo_lock(repo, step_s=0.05))
    finally:
        done.set()
        t.join()
    assert out["uploaded"] == [DIFFS, CARD, MEAN] and not any(p.startswith("snapshots/") for p in store.uploads)


def test_a_job_s_runs_file_is_read_after_a_rebase_not_during_it(runs, store, tmp_dir, monkeypatch):
    """run_backup lists a job's complete runs under the clone's publish lock (code review of 789bdc6d, P3): during a
    rebase that holds the lock with the run's run.json removed, the listing waits, so the complete run is backed up;
    listed during the rebase it would count as not complete and nothing would be backed up, without an error."""
    import functools
    import threading
    from shared_core.common.git import git_cli
    monkeypatch.setattr(transfer, "default_store", lambda: store)
    monkeypatch.setattr(transfer, "repo_lock", functools.partial(git_cli.repo_lock, step_s=0.05))
    runs_file = tmp_dir / "runs_4246.txt"
    runs_file.write_text("vectors/caa/full_knr\n")
    card = runs / CARD
    held, done = threading.Event(), threading.Event()

    def rebase():
        with git_cli.repo_lock(runs, step_s=0.05):
            saved = card.read_bytes()
            card.unlink()
            held.set()
            done.wait(0.5)
            card.write_bytes(saved)
    t = threading.Thread(target=rebase)
    t.start()
    held.wait(5)
    lines = []
    try:
        assert transfer.run_backup(None, [], False, True, str(runs_file), log=lines.append) == 0
    finally:
        done.set()
        t.join()
    assert "1 run(s) listed, 1 complete" in lines[0] and store.uploads == [DIFFS, CARD, MEAN]

