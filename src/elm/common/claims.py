"""A claim on a run folder: two processes must never write one run (the same command submitted twice: two nodes
append to one JSONL file, lines are lost or garbled, and a run one of them finished is changed by the other).

    claim(file, ref)    hold the claim ``file`` for this process; taken when a run starts or resumes and at every
                        run card write (runs.claim_run), and kept until the process exits (atexit: release_all)
    release(file)       give it back (only a claim this process holds is removed)

A claim is a small JSON file (host, pid, Slurm job, run, time) created with O_EXCL, so only one process can make it
(also on NFS v3 or later). runs.py keeps it under data/cache/claims/, which .gitignore leaves out, so it never
reaches git and never sits in the run folder. Another process takes it over only when it is stale:

    the claim names a Slurm job      stale once ``squeue --jobs=<id>`` no longer lists the job as queued or running
                                     (a chain's next task after a time limit: SIGTERM ends python before any exit
                                     handler, and the job is gone); a claim of this very job: its pid decides
    no Slurm job, the same host      stale when its pid is dead (a laptop run killed with SIGKILL)
    anything else, or squeue fails   unknown: refused, and the message names the file to delete by hand

A takeover holds ``<claim>.takeover`` (also O_EXCL) while it removes the stale claim, so two processes that find
the same stale claim cannot both end up holding the run.
"""

from __future__ import annotations

import atexit
import contextlib
import datetime as _dt
import json
import os
import shutil
import socket
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

SUFFIX = ".claim.json"
TAKEOVER_SUFFIX = ".takeover"
FRESH_S = 60.0          # a claim file not readable yet (being written) counts as held this long; a takeover lock too
SQUEUE_TRIES, SQUEUE_PAUSE_S, SQUEUE_TIMEOUT_S = 3, 5.0, 30
# Slurm states of a job whose processes have ended or are being killed (COMPLETING: SIGTERM, then SIGKILL after
# KillWait). Any other state that squeue lists (PENDING, RUNNING, SUSPENDED, REQUEUED, ...) counts as alive.
ENDED_STATES = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "COMPLETING", "DEADLINE", "FAILED", "NODE_FAIL",
                "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}

_held: set[Path] = set()
_registered = False


class ClaimError(RuntimeError):
    """Another process holds the claim (or it cannot be told whether that process still runs)."""


def identity() -> dict:
    """Who this process is: the host, the pid and, inside a Slurm job, the job (and array task)."""
    env = os.environ
    return {"host": socket.gethostname(), "pid": os.getpid(), "slurm_job_id": env.get("SLURM_JOB_ID") or None,
            "slurm_array_job_id": env.get("SLURM_ARRAY_JOB_ID") or None,
            "slurm_array_task_id": env.get("SLURM_ARRAY_TASK_ID") or None}


def is_mine(holder: dict | None) -> bool:
    me = identity()
    return bool(holder) and holder.get("host") == me["host"] and holder.get("pid") == me["pid"]


def _look(file: Path) -> tuple[dict | None, tuple | None]:
    """The claim in ``file`` and a stamp of the file (its text, inode and time), or (None, None) when there is
    none. A claim that cannot be parsed (being written, or broken) is ``{"unreadable": age in seconds}``."""
    try:
        st = file.stat()
        text = file.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, None
    try:
        holder = json.loads(text)
    except json.JSONDecodeError:
        holder = None
    if not isinstance(holder, dict):
        holder = {"unreadable": time.time() - st.st_mtime}
    return holder, (text, st.st_ino, st.st_mtime_ns)


def read(file: str | Path) -> dict | None:
    """The claim in ``file`` (see ``_look``); None when there is none."""
    return _look(Path(file))[0]


def pid_alive(pid) -> bool | None:
    """Whether a process with this pid runs on this host (signal 0): True also for one of another user, False when no
    such process exists, None when the pid cannot be checked (not a number, another error). The one owner: the claims
    here and the publish lock of common/git/git_cli.repo_lock."""
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True                    # it exists, under another user
    except (TypeError, ValueError, OverflowError, OSError):
        return None
    return True


def slurm_job_alive(job_id: str, run: Callable = subprocess.run, sleep: Callable[[float], None] = time.sleep) -> bool | None:
    """True while squeue lists the job as queued or running, False once it ended (or Slurm forgot it), None when
    squeue is missing or fails SQUEUE_TRIES times (a busy controller)."""
    if shutil.which("squeue") is None:
        return None
    for attempt in range(SQUEUE_TRIES):
        try:
            p = run(["squeue", "-h", f"--jobs={job_id}", "-o", "%T"], capture_output=True, text=True,
                    timeout=SQUEUE_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError):
            p = None
        if p is not None and p.returncode == 0:
            return bool(set(p.stdout.split()) - ENDED_STATES)
        if p is not None and "invalid job id" in (p.stderr or "").lower():
            return False               # ended long enough ago that Slurm no longer knows it
        if attempt + 1 < SQUEUE_TRIES:
            sleep(SQUEUE_PAUSE_S)
    return None


def is_alive(holder: dict, job_alive: Callable[[str], bool | None] = slurm_job_alive) -> bool | None:
    """Whether the process of ``holder`` still runs (see the module docstring); None: cannot be told from here."""
    if "unreadable" in holder:
        return holder["unreadable"] < FRESH_S
    me = identity()
    same_host, job = holder.get("host") == me["host"], holder.get("slurm_job_id")
    if job:
        if same_host and job == me["slurm_job_id"]:
            return pid_alive(holder.get("pid"))      # this very job: one python of it ended, another runs now
        return job_alive(str(job))
    if same_host and not me["slurm_job_id"]:
        return pid_alive(holder.get("pid"))
    return None


def describe(holder: dict) -> str:
    if "unreadable" in holder:
        return f"a process that is writing the claim right now (or one that died doing it, {holder['unreadable']:.0f} s ago)"
    job = holder.get("slurm_job_id")
    array = (f", array {holder.get('slurm_array_job_id')} task {holder.get('slurm_array_task_id')}"
             if holder.get("slurm_array_job_id") else "")
    where = f"Slurm job {job}{array} on {holder.get('host')}" if job else f"host {holder.get('host')}"
    return f"{where}, pid {holder.get('pid')}, since {holder.get('since', '?')}"


def _create(file: Path, ref: str) -> bool:
    try:
        fd = os.open(file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps({**identity(), "run": ref,
                            "since": _dt.datetime.now().isoformat(timespec="seconds")}) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return True


def _take_over(file: Path, stale: tuple) -> bool:
    """Remove ``file`` if it is still the stale claim seen (``stale``: its stamp from ``_look``), under the
    takeover lock; False when another process is taking it over right now."""
    lock = file.with_name(file.name + TAKEOVER_SUFFIX)
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
    except FileExistsError:
        with contextlib.suppress(FileNotFoundError):
            if time.time() - lock.stat().st_mtime > FRESH_S:
                lock.unlink()                       # its taker died between two lines: seconds old at most
        return False
    try:
        if _look(file)[1] == stale:                 # not a claim made in the meantime by another process
            with contextlib.suppress(FileNotFoundError):
                file.unlink()
        return True
    finally:
        with contextlib.suppress(FileNotFoundError):
            lock.unlink()


def _hold(file: Path) -> None:
    global _registered
    _held.add(file)
    if not _registered:
        atexit.register(release_all)
        _registered = True


def claim(file: str | Path, ref: str, job_alive: Callable[[str], bool | None] = slurm_job_alive,
          tries: int = 5, pause_s: float = 0.5, sleep: Callable[[float], None] = time.sleep) -> None:
    """Hold the claim ``file`` on run ``ref`` for this process (again: nothing to do), taking over a stale one;
    raise ClaimError naming the process that holds it, with what to do."""
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(tries):
        if _create(file, ref):
            _hold(file)
            return
        holder, stamp = _look(file)
        if holder is None:
            continue                                # released in the meantime: try to create it again
        if is_mine(holder):
            _hold(file)
            return
        alive = is_alive(holder, job_alive)
        if alive is not False:
            unknown = "" if alive else " (whether it still runs cannot be checked from here)"
            raise ClaimError(
                f"{ref} is being written by {describe(holder)}{unknown}: two processes must never write one run "
                f"folder. Wait for it to end, or use another --tag. If no process writes this run any more, delete "
                f"{file} (docs/cluster_explorer.md f).")
        if not _take_over(file, stamp):
            sleep(pause_s)                          # another process is taking it over: look again
    raise ClaimError(f"the claim {file} on {ref} changed hands {tries} times while this process tried to take it; "
                     "another process is starting the same run: wait for it, or use another --tag.")


def claim_wait(file: str | Path, ref: str, wait_s: float, step_s: float, sleep: Callable[[float], None] | None = None,
               job_alive: Callable[[str], bool | None] = slurm_job_alive, log: Callable[[str], object] | None = None) -> None:
    """``claim``, waiting up to ``wait_s`` (``step_s`` between tries) while another live process holds the claim
    (a backup job queued behind another: the second waits for the first instead of writing next to it); after
    ``wait_s`` ClaimError says how long it waited and who holds it. Nothing is taken from a live holder."""
    sleep = sleep or time.sleep
    waited = 0.0
    while True:
        try:
            claim(file, ref, job_alive)
            return
        except ClaimError as e:
            if waited >= wait_s:
                raise ClaimError(f"waited {waited:.0f} s for {ref}, still held: {e}") from None
            if log is not None and waited == 0:
                log(f"waiting up to {wait_s:.0f} s for {ref}: {e}")
            sleep(step_s)
            waited += step_s


def release(file: str | Path) -> None:
    """Remove the claim ``file`` if this process holds it (a claim taken over by another process stays)."""
    file = Path(file)
    _held.discard(file)
    if is_mine(read(file)):
        with contextlib.suppress(FileNotFoundError):
            file.unlink()


def release_all() -> None:
    """Every claim this process holds (registered with atexit by the first claim)."""
    for f in list(_held):
        release(f)
