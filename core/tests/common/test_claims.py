"""A claim on a run folder (shared_core.common.claims): one process writes a run at a time; a claim whose process is gone
is taken over, one whose process may still run is refused with what to do."""

import json
import os
import socket
import subprocess
import sys
import time

import pytest

from shared_core.common import claims  # noqa: E402


@pytest.fixture()
def claim_file(tmp_dir, monkeypatch):
    for key in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"):
        monkeypatch.delenv(key, raising=False)                          # the laptop, unless a test says otherwise
    f = tmp_dir / "claims" / "filter" / "2026-10-16_qwen3-32b_v3-measure.claim.json"
    yield f
    claims.release(f)


def held_by(f, **who):
    """A claim written by another process (``who``: host, pid, slurm_job_id ...)."""
    f.parent.mkdir(parents=True, exist_ok=True)
    holder = {"host": socket.gethostname(), "pid": None, "slurm_job_id": None, "run": "filter/x",
              "since": "2026-10-16T09:00:00", **who}
    f.write_text(json.dumps(holder) + "\n", encoding="utf-8")
    return holder


def dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid                                                          # ended: no process has it now


def test_a_claim_is_this_process_s_until_it_is_released(claim_file):
    claims.claim(claim_file, "filter/2026-10-16_qwen3-32b_v3-measure")
    holder = json.loads(claim_file.read_text(encoding="utf-8"))
    assert holder["host"] == socket.gethostname() and holder["pid"] == os.getpid() and holder["slurm_job_id"] is None
    assert holder["run"] == "filter/2026-10-16_qwen3-32b_v3-measure"
    claims.claim(claim_file, "filter/2026-10-16_qwen3-32b_v3-measure")    # again (plan, then run, then the card): fine
    claims.release(claim_file)
    assert not claim_file.exists()
    claims.release(claim_file)                                            # nothing held: nothing to do


def test_a_live_process_keeps_its_claim(claim_file):
    held_by(claim_file, pid=os.getppid())                                 # the process that started pytest: alive
    with pytest.raises(claims.ClaimError, match=f"being written by host {socket.gethostname()}, pid {os.getppid()}") as e:
        claims.claim(claim_file, "filter/x")
    assert str(claim_file) in str(e.value) and "another --tag" in str(e.value)
    assert json.loads(claim_file.read_text(encoding="utf-8"))["pid"] == os.getppid()   # untouched
    claims.release(claim_file)                                            # not ours: release leaves it
    assert claim_file.exists()


def test_the_claim_of_a_dead_process_is_taken_over(claim_file):
    held_by(claim_file, pid=dead_pid())                                   # a laptop run killed with SIGKILL
    claims.claim(claim_file, "filter/x")
    assert json.loads(claim_file.read_text(encoding="utf-8"))["pid"] == os.getpid()
    assert not claim_file.with_name(claim_file.name + claims.TAKEOVER_SUFFIX).exists()


def test_claim_wait_waits_for_a_live_holder_and_gives_up_after_the_wait(claim_file):
    """A backup queued behind another (offsite/transfer.run_backup): it polls while the holder lives, gives up after
    ``wait_s`` without touching the claim, goes on as soon as the holder ends, and takes a dead holder's at once."""
    held_by(claim_file, pid=os.getppid())
    slept, lines = [], []
    with pytest.raises(claims.ClaimError, match=f"waited 60 s for filter/x, still held: .*pid {os.getppid()}"):
        claims.claim_wait(claim_file, "filter/x", 60, 30, sleep=slept.append, log=lines.append)
    assert slept == [30, 30] and len(lines) == 1 and lines[0].startswith("waiting up to 60 s for filter/x")
    assert json.loads(claim_file.read_text(encoding="utf-8"))["pid"] == os.getppid()   # untouched

    def holder_ends(s):
        slept.append(s)
        claim_file.unlink()
    claims.claim_wait(claim_file, "filter/x", 60, 30, sleep=holder_ends)
    assert slept == [30, 30, 30] and json.loads(claim_file.read_text(encoding="utf-8"))["pid"] == os.getpid()
    claims.release(claim_file)
    held_by(claim_file, pid=dead_pid())
    claims.claim_wait(claim_file, "filter/x", 60, 30, sleep=pytest.fail)              # stale: taken over, no wait
    assert json.loads(claim_file.read_text(encoding="utf-8"))["pid"] == os.getpid()


def test_a_slurm_job_s_claim_lives_as_long_as_squeue_lists_the_job(claim_file, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "11086201")                       # the chain's next task
    held_by(claim_file, host="d3401", pid=4242, slurm_job_id="11086200", slurm_array_job_id="11086199",
            slurm_array_task_id="1")
    asked = []
    with pytest.raises(claims.ClaimError, match="Slurm job 11086200, array 11086199 task 1 on d3401, pid 4242"):
        claims.claim(claim_file, "filter/x", job_alive=lambda job: asked.append(job) or True)
    with pytest.raises(claims.ClaimError, match="cannot be checked from here"):
        claims.claim(claim_file, "filter/x", job_alive=lambda job: None)           # squeue failed: never guess
    claims.claim(claim_file, "filter/x", job_alive=lambda job: False)              # the job ended (its time limit)
    holder = json.loads(claim_file.read_text(encoding="utf-8"))
    assert asked == ["11086200"] and holder["slurm_job_id"] == "11086201" and holder["pid"] == os.getpid()


def test_a_claim_of_this_very_job_is_judged_by_its_pid(claim_file, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "11086200")
    held_by(claim_file, pid=dead_pid(), slurm_job_id="11086200")          # an earlier python of this job ended
    claims.claim(claim_file, "filter/x", job_alive=lambda job: pytest.fail("squeue is not needed"))
    assert json.loads(claim_file.read_text(encoding="utf-8"))["pid"] == os.getpid()


def test_without_slurm_a_claim_from_another_host_is_never_guessed(claim_file):
    held_by(claim_file, host="some-other-laptop", pid=dead_pid())
    with pytest.raises(claims.ClaimError, match="cannot be checked from here"):
        claims.claim(claim_file, "filter/x")


def test_a_claim_being_written_counts_as_held_until_it_is_old(claim_file):
    claim_file.parent.mkdir(parents=True)
    claim_file.write_text('{"host": "d34', encoding="utf-8")              # created, its content not written yet
    with pytest.raises(claims.ClaimError, match="writing the claim right now"):
        claims.claim(claim_file, "filter/x")
    old = time.time() - 2 * claims.FRESH_S
    os.utime(claim_file, (old, old))                                      # its writer died long ago
    claims.claim(claim_file, "filter/x")
    assert json.loads(claim_file.read_text(encoding="utf-8"))["pid"] == os.getpid()


def test_a_takeover_in_progress_elsewhere_makes_it_wait_then_give_up(claim_file):
    held_by(claim_file, pid=dead_pid())
    lock = claim_file.with_name(claim_file.name + claims.TAKEOVER_SUFFIX)
    lock.write_text("", encoding="utf-8")                                 # another process is taking it over now
    slept = []
    with pytest.raises(claims.ClaimError, match="changed hands 3 times"):
        claims.claim(claim_file, "filter/x", tries=3, sleep=slept.append)
    assert slept == [0.5, 0.5, 0.5] and lock.exists()
    old = time.time() - 2 * claims.FRESH_S
    os.utime(lock, (old, old))                                            # that taker died: its lock goes
    claims.claim(claim_file, "filter/x", sleep=slept.append)
    assert json.loads(claim_file.read_text(encoding="utf-8"))["pid"] == os.getpid() and not lock.exists()


def test_a_claim_taken_over_by_another_process_is_not_released_by_the_first(claim_file):
    claims.claim(claim_file, "filter/x")
    held_by(claim_file, pid=os.getppid())                                 # (an impossible takeover, for the test)
    claims.release_all()
    assert claim_file.exists() and json.loads(claim_file.read_text(encoding="utf-8"))["pid"] == os.getppid()


def test_squeue_says_whether_the_job_still_runs(monkeypatch):
    monkeypatch.setattr(claims.shutil, "which", lambda name: "/usr/bin/squeue")
    calls, slept = [], []

    def squeue(rc, out="", err=""):
        def run(cmd, **kw):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, rc, stdout=out, stderr=err)
        return run
    assert claims.slurm_job_alive("7", run=squeue(0, "RUNNING\n")) is True
    assert calls[-1] == ["squeue", "-h", "--jobs=7", "-o", "%T"]
    assert claims.slurm_job_alive("7", run=squeue(0, "PENDING\n")) is True          # requeued: it comes back
    assert claims.slurm_job_alive("7", run=squeue(0, "COMPLETING\n")) is False      # ended, being cleaned up
    assert claims.slurm_job_alive("7", run=squeue(0, "TIMEOUT\n")) is False
    assert claims.slurm_job_alive("7", run=squeue(0, "")) is False                  # no longer listed
    assert claims.slurm_job_alive("7", run=squeue(1, err="slurm_load_jobs error: Invalid job id specified")) is False
    assert claims.slurm_job_alive("7", run=squeue(1, err="Socket timed out on send/recv"), sleep=slept.append) is None
    assert slept == [claims.SQUEUE_PAUSE_S] * (claims.SQUEUE_TRIES - 1)
    monkeypatch.setattr(claims.shutil, "which", lambda name: None)
    assert claims.slurm_job_alive("7") is None                                       # no Slurm here: unknown


def test_pid_alive_says_true_false_or_cannot_tell():
    """The one liveness check (also the publish lock's, common/git/git_cli.repo_lock): this process lives, an ended one
    does not, a pid that is not a number cannot be checked (None, never a guess)."""
    ended = subprocess.Popen(["true"])
    ended.wait()
    assert claims.pid_alive(os.getpid()) is True and claims.pid_alive(str(os.getpid())) is True
    assert claims.pid_alive(ended.pid) is False
    assert claims.pid_alive("not a pid") is None and claims.pid_alive(None) is None
