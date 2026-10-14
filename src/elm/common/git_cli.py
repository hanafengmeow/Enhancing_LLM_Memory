"""The git command line, for publishing results from a clone (common/publish.py): every call without a
prompt (GIT_TERMINAL_PROMPT=0, GIT_EDITOR=true, so nothing waits in a batch job), a lock folder in .git/
that keeps two jobs from running git at once, a commit of exactly the given paths, a fast-forward push.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

REMOTE, BRANCH = "origin", "main"
LOCK_NAME = "elm-publish.lock"               # a folder in .git/: mkdir is atomic, also on NFS
LOCK_WAIT_S, LOCK_STALE_S, LOCK_STEP_S = 300.0, 3600.0, 5.0   # the wait stays below job.sh's 600 s timeout


class GitError(RuntimeError):
    """A git step failed or the clone is not in a state that can be published; nothing was pushed."""


def git(repo: str | Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_EDITOR": "true"}
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env)
    if check and p.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {(p.stderr or p.stdout).strip()}")
    return p


def git_paths(out: str) -> list[str]:
    return [p for p in out.split("\0") if p]


def git_dir(repo: Path) -> Path:
    return Path(git(repo, "rev-parse", "--absolute-git-dir").stdout.strip())


@contextlib.contextmanager
def repo_lock(repo: str | Path, wait_s: float = LOCK_WAIT_S, stale_s: float = LOCK_STALE_S,
              step_s: float = LOCK_STEP_S, sleep: Callable[[float], None] = time.sleep):
    """Hold .git/elm-publish.lock while the block runs. Waits up to ``wait_s`` for another holder; a lock
    older than ``stale_s`` belongs to a process that died and is taken over."""
    lock = git_dir(Path(repo)) / LOCK_NAME
    waited = 0.0
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            try:
                age = time.time() - lock.stat().st_mtime
            except FileNotFoundError:
                continue                                         # released in the meantime
            if age >= stale_s:
                with contextlib.suppress(OSError):
                    lock.rmdir()
                continue
            if waited >= wait_s:
                raise GitError(f"{lock} has been held for {age:.0f} s by another job; if no job of ours is "
                                   "publishing, remove that empty folder and run again") from None
            sleep(step_s)
            waited += step_s
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            lock.rmdir()


def tracked_changes(repo: Path) -> list[str]:
    """Tracked files that differ from HEAD (staged or not)."""
    return [e[3:] for e in git_paths(git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=no").stdout)]


def operation_in_progress(repo: Path) -> bool:
    """A rebase, merge or cherry-pick was started in this clone and not finished."""
    d = git_dir(repo)
    return any((d / n).exists() for n in ("rebase-merge", "rebase-apply", "MERGE_HEAD", "CHERRY_PICK_HEAD"))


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


def push(repo: Path) -> tuple[bool, str]:
    """Push HEAD to origin/main; git itself refuses anything that is not a fast-forward."""
    p = git(repo, "push", "-q", REMOTE, f"HEAD:{BRANCH}", check=False)
    lines = [ln.strip() for ln in (p.stderr or p.stdout).splitlines() if ln.strip() and not ln.startswith("hint:")]
    return p.returncode == 0, "; ".join(lines)
