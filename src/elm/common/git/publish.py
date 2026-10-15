"""Run results reach GitHub through git (the cluster workflow, docs/cluster.md section e). The cluster clone
lives in the home folder; every job writes its run folders there and runs its code from its own snapshot
(~/elm_jobs/<job id>, scripts/cluster/job.sh). Two calls (scripts/cluster/push_results.py):

  publish_job(repo, refs)  end of a job (job.sh): commit the complete run folders the job wrote (``refs``, read from
                           the $ELM_JOB_RUNS file that runs.write_run_card fills) and data/INDEX.md on top of what the
                           clone holds now (a sync may have pulled meanwhile), then push only if that is a fast-forward
                           (else the next submit.sh or sync does); it never fetches, merges or rebases.
  sync(repo)               the laptop, or a CPU job on the cluster (scripts/cluster/sync.sh; never a login node, where
                           submit.sh syncs with plain git): commit every complete run not committed yet, rebase onto
                           origin/main (a conflict in data/INDEX.md: rebuild it), push; if only the push failed: "not pushed".

A run that is not complete is never committed (``unfinished`` lists them for job.sh). A file over MAX_FILE_BYTES
never goes to git (GitHub refuses files over 100 MB): the run's not_in_git.txt lists it, and upstream.check_upstream
refuses the run where it is missing. Commits and pushes stay under PUSH_PART_BYTES each (GitHub refuses a push over
2 GB), every run.json in the last commit. A lock folder in .git/ keeps two jobs from running git at once (it names its
holder: git_cli.repo_lock); an unfinished rebase or a left .git/index.lock is refused. git never prompts.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path

from .git_cli import (BRANCH, PUSH_PART_BYTES, REMOTE, GitError, check_clone_state, commit, git, git_paths,
                      is_pushed, operation_in_progress, push_in_parts, repo_lock, tracked_changes)
from ..runs import RUN_CARD, is_finished, read_run_card
from ..upstream import NOT_IN_GIT_FILE, write_not_in_git

PublishError = GitError   # a git step failed or the clone cannot be published as it is; nothing was pushed

RUNS_PATH = "data/runs"                      # where run folders live, relative to the repository
INDEX_PATH = "data/INDEX.md"                 # rebuilt in full from the run cards (index.rebuild_index)
MAX_FILE_BYTES = 95_000_000                  # GitHub refuses files over 100 MB
WARN_FILE_BYTES = 50_000_000                 # ... and warns about files over 50 MB
SYNC_ATTEMPTS = 3                            # fetch, rebase, push; again when someone pushed in between
NOT_PUSHED = 3                               # exit status of push_results.py: committed here, not pushed yet
NOTHING_NEW = "nothing new to push"
LAST_FILES = (RUN_CARD, NOT_IN_GIT_FILE)     # a run's files that go into the last commit of a publish


def run_dir_of(repo: Path, rel: str) -> Path | None:
    """The run folder (the nearest folder with a run.json) that holds the path ``rel`` under data/runs/."""
    root = (repo / RUNS_PATH).resolve()
    d = (repo / rel).resolve().parent
    while d != root and root in d.parents:
        if (d / RUN_CARD).is_file():
            return d
        d = d.parent
    return None


def job_run_dirs(repo: Path, refs: Iterable[str]) -> tuple[list[Path], list[tuple[str, str]]]:
    """The complete run folders among ``refs`` and, for the others, ``(ref, why it is left out)``."""
    root = (repo / RUNS_PATH).resolve()
    run_dirs, skipped = [], []
    for ref in dict.fromkeys(r.strip() for r in refs if r.strip()):
        d = (root / ref).resolve()
        if root not in d.parents or not d.is_dir():
            skipped.append((ref, "no such run folder under data/runs/"))
        elif not is_finished(d):
            skipped.append((ref, f"not complete (status {(read_run_card(d) or {}).get('status')!r})"))
        else:
            run_dirs.append(d)
    return run_dirs, skipped


def unfinished(repo: str | Path, refs: Iterable[str]) -> list[tuple[str, str]]:
    """``(ref, why)`` for every run of ``refs`` that is not complete (job.sh keeps a chain's waiting tasks then)."""
    return job_run_dirs(Path(repo).resolve(), refs)[1]


def changed_run_dirs(repo: Path) -> list[Path]:
    """Run folders with files that are new or changed in the working tree (not committed yet)."""
    out = git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--", RUNS_PATH).stdout
    entries, dirs, i = out.split("\0"), set(), 0
    while i < len(entries):
        entry, i = entries[i], i + 1
        if not entry:
            continue
        if "R" in entry[:2] or "C" in entry[:2]:                 # a rename or copy: its source path follows
            i += 1
        d = run_dir_of(repo, entry[3:])
        if d is not None:
            dirs.add(d)
    return sorted(dirs)


def run_files(repo: Path, run_dir: Path) -> list[str]:
    """The files of a run folder that git would take: new ones (not ignored) and changed tracked ones."""
    rel = os.path.relpath(run_dir, repo)
    new = git_paths(git(repo, "ls-files", "-z", "--others", "--exclude-standard", "--", rel).stdout)
    changed = git_paths(git(repo, "ls-files", "-z", "--modified", "--", rel).stdout)
    return sorted(set(new) | set(changed))


def stage(repo: Path, run_dirs: Iterable[Path], max_bytes: int = MAX_FILE_BYTES) -> tuple[list[str], list[tuple[str, int]]]:
    """``git add`` the run folders' files up to ``max_bytes``; a bigger file is never given to git (git
    would store a copy in .git) and is listed in the run's not_in_git.txt instead, which is added.
    Returns the added paths and the (path, bytes) left out."""
    added, too_big = [], []
    for d in run_dirs:
        small, big = [], []
        for p in run_files(repo, d):
            f = repo / p
            if f.is_file() and f.stat().st_size > max_bytes:
                big.append((p, f.stat().st_size))
            else:
                small.append(p)
        if big:
            marker = write_not_in_git(d, [(os.path.relpath(repo / p, d), n) for p, n in big])
            small = sorted(set(small) | {os.path.relpath(marker, repo)})
        added += small
        too_big += big
    for i in range(0, len(added), 200):
        git(repo, "add", "-A", "--", *added[i:i + 200])
    return added, too_big


def stage_index(repo: Path, rebuild_index: Callable[[], object]) -> list[str]:
    rebuild_index()
    if not (repo / INDEX_PATH).exists():
        return []
    git(repo, "add", "--", INDEX_PATH)
    return [INDEX_PATH]


def message(refs: list[str], too_big: list[tuple[str, int]], label: str = "") -> str:
    head = "Results: " + (", ".join(refs) if refs else "data/INDEX.md") + (f" ({label})" if label else "")
    if not too_big:
        return head
    body = "\n".join(f"- {p} ({n / 1e6:.0f} MB)" for p, n in too_big)
    return f"{head}\n\nNot in git (over {MAX_FILE_BYTES / 1e6:.0f} MB; listed in the run's not_in_git.txt):\n{body}"


def commit_in_parts(repo: Path, text: str, paths: list[str], part_bytes: int = PUSH_PART_BYTES) -> int:
    """Commit ``paths`` (staged) in as many commits as keep each one's files under ``part_bytes`` (a file is never
    split), so every push stays under GitHub's 2 GB limit. Every run.json and not_in_git.txt and data/INDEX.md go
    into the last commit: on GitHub a run folder has its run card, which makes it a run, only once all its files
    are there, even when a push in the middle failed. Several commits: "(part i of n)". Returns the count."""
    paths = sorted(set(paths))
    last = [p for p in paths if p == INDEX_PATH or Path(p).name in LAST_FILES]
    parts, size = [[]], 0
    for p in (p for p in paths if p not in last):
        n = (repo / p).stat().st_size if (repo / p).is_file() else 0
        if parts[-1] and size + n > part_bytes:
            parts, size = parts + [[]], 0
        parts[-1].append(p)
        size += n
    parts[-1] += last
    head, _, body = text.partition("\n")
    k = len(parts)                                           # the body (files not in git) goes with the last part
    return sum(commit(repo, text if k == 1 else f"{head} (part {i} of {k})" + (f"\n{body}" if i == k and body else ""),
                      part) for i, part in enumerate(parts, 1))


def _report(repo: Path, run_dirs: list[Path], skipped, added, too_big, committed, pushed, push_message) -> dict:
    root = (repo / RUNS_PATH).resolve()
    return {"runs": [d.relative_to(root).as_posix() for d in run_dirs], "skipped": skipped, "too_big": too_big,
            "large": [p for p in added if (repo / p).is_file() and (repo / p).stat().st_size > WARN_FILE_BYTES],
            "committed": committed, "pushed": pushed, "push_message": push_message,
            "head": git(repo, "rev-parse", "--short", "HEAD").stdout.strip()}


def publish_job(repo: str | Path, refs: Iterable[str], rebuild_index: Callable[[], object], label: str = "",
                max_bytes: int = MAX_FILE_BYTES, lock=repo_lock, part_bytes: int = PUSH_PART_BYTES) -> dict:
    """Commit the complete run folders named by ``refs`` (``filter/<run id>``, ``vectors/caa/<run id>``)
    and data/INDEX.md, then push if that is a fast-forward. Never fetches, merges or rebases. Refuses
    (PublishError) while a rebase is unfinished or .git/index.lock exists."""
    repo = Path(repo).resolve()
    root = (repo / RUNS_PATH).resolve()
    run_dirs, skipped = job_run_dirs(repo, refs)
    with lock(repo):
        check_clone_state(repo)                              # under the lock: another job's git is not running now
        added, too_big, committed = [], [], False
        if run_dirs:                                         # nothing of this job's: commit nothing
            added, too_big = stage(repo, run_dirs, max_bytes)
            added += stage_index(repo, rebuild_index)
            text = message([d.relative_to(root).as_posix() for d in run_dirs], too_big, label)
            committed = commit_in_parts(repo, text, added, part_bytes) > 0
        if not committed and is_pushed(repo):
            return _report(repo, run_dirs, skipped, added, too_big, False, True, NOTHING_NEW)
        pushed, push_message = push_in_parts(repo, part_bytes)
        return _report(repo, run_dirs, skipped, added, too_big, committed, pushed, push_message)


def rebase_onto(repo: Path, upstream: str, rebuild_index: Callable[[], object], max_steps: int = 500) -> None:
    """``git rebase upstream``; a conflict in data/INDEX.md alone is solved by rebuilding the file. Any
    other conflict, and any error or interruption on the way, aborts the rebase (the clone is left as it
    was) and raises."""
    try:
        p = git(repo, "rebase", "-q", upstream, check=False)
        for _ in range(max_steps):
            if p.returncode == 0 and not operation_in_progress(repo):
                return
            conflicted = git_paths(git(repo, "diff", "--name-only", "--diff-filter=U", "-z").stdout)
            if conflicted == [INDEX_PATH]:
                stage_index(repo, rebuild_index)
                p = git(repo, "rebase", "--continue", check=False)
            elif not conflicted and operation_in_progress(repo) and not tracked_changes(repo):
                # empty (its change is upstream): skip; a pick stopped by a job's new data/INDEX.md is dirty, not empty
                p = git(repo, "rebase", "--skip", check=False)
            else:
                raise PublishError(f"rebase onto {upstream} stopped on {conflicted or (p.stderr or p.stdout).strip()}; "
                                   "the clone is back where it was and nothing was pushed")
        raise PublishError(f"rebase onto {upstream} did not finish within {max_steps} steps; nothing was pushed")
    except BaseException:
        if operation_in_progress(repo):
            git(repo, "rebase", "--abort", check=False)
        raise


def our_jobs(repo: str | Path) -> list[str]:
    """This user's Slurm jobs (queued or running) whose working folder is the clone, as "<id> <name> <state>"; none
    where Slurm is missing (the laptop). Only jobs of the old kind (before 2026-10-15) run the clone's own code there;
    a job from today's submit.sh works in ~/elm_jobs from its snapshot and never blocks a sync."""
    if shutil.which("squeue") is None:
        return []
    p = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i|%j|%T|%Z"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise PublishError(f"squeue failed, so it is unknown whether a job uses this clone: {p.stderr.strip()}")
    here = str(Path(repo).resolve())
    rows = [line.split("|") for line in p.stdout.splitlines() if line.count("|") == 3]
    return [" ".join(r[:3]) for r in rows if str(Path(r[3]).resolve()) == here]


def job_refs(runs_file: str | Path | None) -> list[str]:
    """The run references a job listed in its $ELM_JOB_RUNS file (none when the file is missing)."""
    f = Path(runs_file) if runs_file else None
    return f.read_text(encoding="utf-8").split() if f is not None and f.exists() else []


def describe(out: dict) -> str:
    """What publish_job or sync did, for the job log or the terminal."""
    lines = [f"runs committed: {', '.join(out['runs']) or 'none'} (commit made: {'yes' if out['committed'] else 'no'}; HEAD {out['head']})"]
    lines += [f"not committed: {ref}: {why}" for ref, why in out["skipped"]]
    lines += [f"NOT IN GIT, over {MAX_FILE_BYTES / 1e6:.0f} MB (GitHub refuses it; it stays in the clone and is listed "
              f"in its run's not_in_git.txt): {p} ({n / 1e6:.0f} MB)" for p, n in out["too_big"]]
    lines += [f"large file committed (over {WARN_FILE_BYTES / 1e6:.0f} MB): {p}" for p in out["large"]]
    lines.append(("on GitHub: " + (out["push_message"] or "pushed")) if out["pushed"] else
                 f"NOT pushed: {out['push_message'] or 'refused'}; the next submit.sh pushes it (plain git), or "
                 "scripts/cluster/sync.sh (a CPU job) when GitHub has new commits meanwhile")
    return "\n".join(lines)


def sync(repo: str | Path, rebuild_index: Callable[[], object], max_bytes: int = MAX_FILE_BYTES,
         lock=repo_lock, attempts: int = SYNC_ATTEMPTS, jobs: Callable[[Path], list[str]] = our_jobs,
         part_bytes: int = PUSH_PART_BYTES) -> dict:
    """Commit every complete run folder not committed yet (and data/INDEX.md), rebase onto origin/main, push; on
    the laptop or in a CPU job (sync.sh), never on a login node. Refuses, before changing anything, while a job of
    the old kind runs its code from this clone (``our_jobs``; jobs running from snapshots are fine: their unfinished
    runs are not committed), while the clone is in the middle of something (check_clone_state), and while tracked
    files other than results differ from the last commit. A failed fetch or rebase raises; when only the push failed
    (``attempts`` times): "not pushed" (push_results.py exits NOT_PUSHED), the code is origin's, the results wait."""
    repo = Path(repo).resolve()
    running = jobs(repo)
    if running:
        raise PublishError("jobs of the old kind (submitted before job snapshots) are queued or running from this "
                           "clone and run its code, so it must not change now: " + "; ".join(running)
                           + ". Wait for them, or submit next to them with submit.sh --no-sync")
    with lock(repo):                     # a job running from its snapshot may be publishing: wait as a job does
        check_clone_state(repo)
        code = [p for p in tracked_changes(repo) if p != INDEX_PATH and not p.startswith(RUNS_PATH + "/")]
        if code:
            raise PublishError("files other than results differ from the last commit: " + ", ".join(code[:10])
                               + (" ..." if len(code) > 10 else "") + ". Nothing was changed. On the laptop, commit or "
                               "stash them first; on the cluster code is never edited: git restore <file>")
        changed = changed_run_dirs(repo)
        run_dirs = [d for d in changed if is_finished(d)]
        root = (repo / RUNS_PATH).resolve()
        skipped = [(d.relative_to(root).as_posix(), "not complete") for d in changed if d not in run_dirs]
        added, too_big = stage(repo, run_dirs, max_bytes)
        added += stage_index(repo, rebuild_index)
        refs = [d.relative_to(root).as_posix() for d in run_dirs]
        text = message(refs, too_big, f"sync, {socket.gethostname().split('.')[0]}")
        committed = commit_in_parts(repo, text, added, part_bytes) > 0
        left = tracked_changes(repo)
        if left:
            raise PublishError("tracked files still differ from the last commit: " + ", ".join(left[:10])
                               + ". The results are committed here; nothing was pushed")
        push_message = ""
        for attempt in range(attempts):
            try:
                git(repo, "fetch", "-q", REMOTE, BRANCH)
            except GitError as e:
                if attempt == 0:
                    raise                     # origin's code never reached this clone: a job would run old code
                push_message += f"; then the fetch failed: {e}"
                break                         # an earlier attempt rebased onto origin: the code is origin's
            rebase_onto(repo, f"{REMOTE}/{BRANCH}", rebuild_index)
            pushed, push_message = push_in_parts(repo, part_bytes)
            if pushed:
                return _report(repo, run_dirs, skipped, added, too_big, committed, True, push_message)
        return _report(repo, run_dirs, skipped, added, too_big, committed, False,
                       f"{push_message} (the clone is rebased onto {REMOTE}/{BRANCH}, so its code is GitHub's)")
