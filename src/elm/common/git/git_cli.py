"""The git command line, for publishing results from a clone (common/git/publish.py): every call without a
prompt (GIT_TERMINAL_PROMPT=0, GIT_EDITOR=true, so nothing waits in a batch job), a lock folder in .git/
that keeps two jobs from running git at once (it names its holder, pid and host, so a lock left by a killed
publish on the same host is taken over at once), a refusal while the clone is in the middle of something (an
unfinished rebase, a left index.lock), a commit of exactly the given paths, fast-forward pushes of at most
PUSH_PART_BYTES each (GitHub refuses a push over 2 GB), and the files git tracks (for data/INDEX.md).
"""

from __future__ import annotations

import contextlib
import os
import socket
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

REMOTE, BRANCH = "origin", "main"
LOCK_NAME = "elm-publish.lock"               # a folder in .git/: mkdir is atomic, also on NFS
LOCK_OWNER = "owner"                         # the file inside it: "<pid> <host>" of the process that holds it
LOCK_WAIT_S, LOCK_STALE_S, LOCK_STEP_S = 300.0, 3600.0, 5.0   # the wait stays below job.sh's 600 s timeout
PUSH_PART_BYTES = 1_500_000_000              # GitHub refuses a push over 2 GB; every push stays below this
INDEX_LOCK, INDEX_LOCK_WAIT_S = "index.lock", 10.0   # git's own lock of its index, in .git/, and how long a
                                                      # publish waits for a running git command to release it
# An operation started and not finished (its marker in .git/, what it is, the command that undoes it).
UNFINISHED = (("rebase-merge", "a rebase", "rebase --abort"), ("rebase-apply", "a rebase", "rebase --abort"),
              ("MERGE_HEAD", "a merge", "merge --abort"), ("CHERRY_PICK_HEAD", "a cherry-pick", "cherry-pick --abort"))


class GitError(RuntimeError):
    """A git step failed or the clone is not in a state that can be published; nothing was pushed."""


def git(repo: str | Path, *args: str, check: bool = True, input: str | None = None) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_EDITOR": "true"}
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env, input=input)
    if check and p.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {(p.stderr or p.stdout).strip()}")
    return p


def git_paths(out: str) -> list[str]:
    return [p for p in out.split("\0") if p]


def git_dir(repo: Path) -> Path:
    return Path(git(repo, "rev-parse", "--absolute-git-dir").stdout.strip())


def lock_owner(lock: Path) -> tuple[int, str] | None:
    """``(pid, host)`` written inside the lock folder by its holder; None for a lock without it (being taken
    this moment, or left by the code before 2026-10-15)."""
    try:
        pid, host = (lock / LOCK_OWNER).read_text(encoding="utf-8").split()[:2]
        return int(pid), host
    except (OSError, ValueError):
        return None


def process_alive(pid: int) -> bool:
    """Whether a process with this pid runs on this host (signal 0; one of another user counts as alive)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def release_lock(lock: Path) -> None:
    with contextlib.suppress(OSError):
        (lock / LOCK_OWNER).unlink()
    with contextlib.suppress(OSError):
        lock.rmdir()


@contextlib.contextmanager
def repo_lock(repo: str | Path, wait_s: float = LOCK_WAIT_S, stale_s: float = LOCK_STALE_S,
              step_s: float = LOCK_STEP_S, sleep: Callable[[float], None] = time.sleep,
              alive: Callable[[int], bool] = process_alive):
    """Hold .git/elm-publish.lock while the block runs, with this process's pid and host written inside it.
    Another holder: its lock is taken over at once when it was taken on this host by a process that no longer
    runs (a publish killed by the node or by Slurm; SIGKILL leaves the folder behind); a holder on another host
    (a job on another node) cannot be checked, so its lock is waited for up to ``wait_s`` and taken over only
    when older than ``stale_s``, as is a lock without an owner."""
    lock = git_dir(Path(repo)) / LOCK_NAME
    host = socket.gethostname()
    waited = 0.0
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            owner = lock_owner(lock)
            try:
                age = time.time() - lock.stat().st_mtime
            except FileNotFoundError:
                continue                                         # released in the meantime
            dead_here = owner is not None and owner[1] == host and not alive(owner[0])
            if dead_here or age >= stale_s:
                release_lock(lock)
                continue
            if waited >= wait_s:
                holder = f"pid {owner[0]} on {owner[1]}" if owner else "another job"
                raise GitError(f"{lock} has been held for {age:.0f} s by {holder}; if no job of ours is "
                               f"publishing, remove that folder (rm -r {lock}) and run again") from None
            sleep(step_s)
            waited += step_s
    try:
        (lock / LOCK_OWNER).write_text(f"{os.getpid()} {host}\n", encoding="utf-8")
        yield
    finally:
        release_lock(lock)


def tracked_changes(repo: Path) -> list[str]:
    """Tracked files that differ from HEAD (staged or not)."""
    return [e[3:] for e in git_paths(git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=no").stdout)]


def tracked_files(folder: str | Path, *paths: str) -> set[str] | None:
    """The files in git's index under ``paths``, relative to ``folder`` (``git ls-files``); None when ``folder``
    is not in a git repository or git is missing."""
    try:
        p = git(folder, "ls-files", "-z", "--", *paths, check=False)
    except OSError:
        return None
    return set(git_paths(p.stdout)) if p.returncode == 0 else None


def operation_in_progress(repo: Path) -> bool:
    """A rebase, merge or cherry-pick was started in this clone and not finished."""
    d = git_dir(repo)
    return any((d / name).exists() for name, _, _ in UNFINISHED)


def check_clone_state(repo: Path, wait_s: float = INDEX_LOCK_WAIT_S, step_s: float = 1.0,
                      sleep: Callable[[float], None] | None = None) -> None:
    """Raise GitError, with the way out, when the clone cannot be published as it is: a rebase, merge or
    cherry-pick left unfinished (a sync killed in the middle), or .git/index.lock left by another git command
    (one killed while it ran, or one still running after ``wait_s``: a running command holds it for moments).
    Publishing over either would fail half-way or mix two states."""
    sleep = sleep or time.sleep
    d = git_dir(repo)
    for name, what, undo in UNFINISHED:
        if (d / name).exists():
            raise GitError(f"{what} is unfinished in {repo}: `git -C {repo} {undo}` puts the clone back where it "
                           "was (commits made before it are kept); then run again (docs/cluster.md f)")
    lock, waited = d / INDEX_LOCK, 0.0
    while lock.exists() and waited < wait_s:
        sleep(step_s)
        waited += step_s
    if lock.exists():
        age = ""
        with contextlib.suppress(OSError):
            age = f", {time.time() - lock.stat().st_mtime:.0f} s old"
        raise GitError(f"{lock} exists{age}: another git command is running in this clone, or one was killed while "
                       "it ran. If none runs (`ps -u $USER -o pid,etime,args | grep '[g]it '` shows nothing), delete "
                       f"it (rm {lock}) and run again (docs/cluster.md f)")


def commit(repo: Path, message: str, paths: list[str]) -> bool:
    """Commit exactly ``paths`` (nothing else that may be staged), as the clone's own git identity; False
    when they hold no change."""
    paths = sorted(set(paths))
    if not paths or git(repo, "diff", "--cached", "--quiet", "--", *paths, check=False).returncode == 0:
        return False
    for key in ("user.name", "user.email"):
        if not git(repo, "config", key, check=False).stdout.strip():
            raise GitError(f"git config {key} is not set in {repo}: set the repository's identity once "
                           "(docs/cluster.md section a)")
    git(repo, "commit", "-q", "-m", message, "--", *paths)
    return True


def is_pushed(repo: Path) -> bool:
    """HEAD is already in origin/main as this clone last saw it (nothing to push)."""
    return git(repo, "merge-base", "--is-ancestor", "HEAD", f"refs/remotes/{REMOTE}/{BRANCH}", check=False).returncode == 0


def push(repo: Path, rev: str = "HEAD") -> tuple[bool, str]:
    """Push ``rev`` to origin/main; git itself refuses anything that is not a fast-forward."""
    p = git(repo, "push", "-q", REMOTE, f"{rev}:refs/heads/{BRANCH}", check=False)
    lines = [ln.strip() for ln in (p.stderr or p.stdout).splitlines() if ln.strip() and not ln.startswith("hint:")]
    return p.returncode == 0, "; ".join(lines)


def unpushed(repo: Path) -> tuple[str | None, list[str]]:
    """origin/main as this clone last saw it (None before its first fetch) and the commits of HEAD it lacks,
    oldest first."""
    base: str | None = f"refs/remotes/{REMOTE}/{BRANCH}"
    if git(repo, "rev-parse", "-q", "--verify", f"{base}^{{commit}}", check=False).returncode != 0:
        base = None
    return base, git(repo, "rev-list", "--reverse", "--topo-order", "HEAD", *([f"^{base}"] if base else [])).stdout.split()


def objects_bytes(repo: Path, rev: str, have: str | None) -> int:
    """The bytes of the objects ``rev`` needs that ``have`` lacks, uncompressed: an upper bound of what a push
    of ``rev`` sends to a remote that has ``have``."""
    listed = git(repo, "rev-list", "--objects", rev, *([f"^{have}"] if have else [])).stdout
    ids = "".join(line.split(" ", 1)[0] + "\n" for line in listed.splitlines() if line.strip())
    sizes = git(repo, "cat-file", "--batch-check=%(objectsize)", input=ids).stdout.split()
    return sum(int(s) for s in sizes if s.isdigit())


def push_parts(repo: Path, max_bytes: int = PUSH_PART_BYTES) -> list[str]:
    """The commits to push one after another (the last commit of each part) so that no push carries more than
    ``max_bytes``; a single commit bigger than that is a part of its own (publish.commit_in_parts keeps commits
    below it)."""
    have, commits = unpushed(repo)
    ends, size, prev = [], 0, have
    for c in commits:
        n = objects_bytes(repo, c, prev)
        if size and size + n > max_bytes:
            ends.append(prev)
            size = 0
        size, prev = size + n, c
    return ends + commits[-1:]


def push_in_parts(repo: Path, max_bytes: int = PUSH_PART_BYTES) -> tuple[bool, str]:
    """Push HEAD to origin/main in fast-forwards of at most ``max_bytes`` each (``push_parts``). Stops at the
    first refused part; the parts before it are on GitHub, each a complete commit of the history."""
    ends = push_parts(repo, max_bytes)
    if len(ends) <= 1:
        return push(repo)
    for i, end in enumerate(ends, 1):
        ok, msg = push(repo, end)
        if not ok:
            return False, f"part {i} of {len(ends)}: {msg}" + (f" (parts 1-{i - 1} are on GitHub)" if i > 1 else "")
    return True, f"pushed in {len(ends)} parts of at most {max_bytes / 1e9:.1f} GB"
