"""What git takes from a clone when results are published (common/git/publish.py): the complete run folders of a job,
or every run folder that changed; the files of a run folder git would take, up to MAX_FILE_BYTES each (GitHub refuses
files over 100 MB: a bigger file is never given to git, the run's not_in_git.txt lists it, and upstream.check_upstream
refuses the run where it is missing); data/INDEX.md, rebuilt from the run cards (index.rebuild_index); and data/offsite.csv when it
is new or changed (the backup job writes it and its own commit can fail with the clone in the middle of a rebase, so
a sync takes it with the results instead of refusing it as changed code: review of 2026-10-21, finding 7). Split from
publish.py by job on 2026-10-21 (what to stage here; the commit, push, rebase and sync flows there).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from pathlib import Path

from .git_cli import git, git_paths
from ..config import load_config
from ..runs import RUN_CARD, is_finished, read_run_card
from ..upstream import write_not_in_git

RUNS_PATH = "data/runs"                      # where run folders live, relative to the repository
INDEX_PATH = "data/INDEX.md"                 # rebuilt from the run cards (index.rebuild_index)
MANIFEST_KEY = "offsite_manifest"            # base.yaml paths: data/offsite.csv, written by common/offsite (the backup job)
MAX_FILE_BYTES = 95_000_000                  # GitHub refuses files over 100 MB
WARN_FILE_BYTES = 50_000_000                 # ... and warns about files over 50 MB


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


def manifest_path() -> str:
    """data/offsite.csv relative to the repository (base.yaml paths.offsite_manifest)."""
    return str(load_config()["paths"][MANIFEST_KEY])


def stage_manifest(repo: Path) -> list[str]:
    """``git add`` data/offsite.csv when it is new or differs from the last commit (the module docstring: the backup
    job writes it; a sync takes it with the results). Returns the path when added."""
    rel = manifest_path()
    if not git(repo, "status", "--porcelain=v1", "-z", "--", rel).stdout:
        return []
    git(repo, "add", "--", rel)
    return [rel]
