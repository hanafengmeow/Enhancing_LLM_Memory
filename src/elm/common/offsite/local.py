"""What of a run exists only in this clone, and the packing of an unfinished run folder (docs/offsite_data.md).

A complete run (run.json ``status: complete``) is in git except its git-ignored files and the files too big for
GitHub (its not_in_git.txt): those are backed up one by one, at their repository path. A run that is not complete is
not in git (common/git/publish.py commits complete runs only), so a folder with any untracked file is backed up whole,
as one snapshot; an unfinished run that git holds whole (an old partial run) needs nothing. Leftovers of a killed write (``.*.tmp``, common/files.temp_file_for) and __pycache__ are never backed up.
"""

from __future__ import annotations

import gzip
import tarfile
from dataclasses import dataclass
from pathlib import Path

from ..config import data_root
from ..git.git_cli import git, git_paths
from ..runs import is_finished, resolve_run
from .manifest import FILE, SNAPSHOT


@dataclass(frozen=True)
class LocalObject:
    kind: str        # file | snapshot
    path: str        # repository path (posix, relative to data_root())
    local: Path      # the file, or the run folder to pack


def repo_path(p: str | Path) -> str:
    """``p`` relative to the project folder whose data/ is used (config.data_root()), posix."""
    return Path(p).resolve().relative_to(data_root().resolve()).as_posix()


def skipped(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return "__pycache__" in rel.split("/") or (name.startswith(".") and name.endswith(".tmp"))


def untracked_files(folder: Path) -> list[str]:
    """Repository paths of the files under ``folder`` that git does not track (git-ignored ones included)."""
    root = data_root()
    out = git(root, "ls-files", "-z", "--others", "--", repo_path(folder)).stdout
    return sorted(p for p in git_paths(out) if not skipped(p))


def objects_of_run(ref: str) -> list[LocalObject]:
    """What of run ``ref`` (``gap/<run id>``, ``steer/<run id>.shard1of4``) is only here: the untracked files of a
    complete run, or the whole folder of a run that is not complete and has an untracked file. ValueError when the
    folder does not exist."""
    run_dir = resolve_run(ref)
    if not run_dir.is_dir():
        raise ValueError(f"no run folder {ref} here ({run_dir})")
    untracked = untracked_files(run_dir)
    if is_finished(run_dir):
        return [LocalObject(FILE, p, data_root() / p) for p in untracked]
    return [LocalObject(SNAPSHOT, repo_path(run_dir), run_dir)] if untracked else []


def pack(run_dir: Path, out: Path) -> Path:
    """The run folder as one .tar.gz whose members carry their repository paths (data/runs/...), so ``unpack`` into
    the project folder puts them back where they were."""
    out.parent.mkdir(parents=True, exist_ok=True)
    # gzip's header without a time or a name, and the members in sorted order: an unchanged folder packs to the same bytes,
    # so backing it up twice on one day is recognised by its sha256 (manifest.add).
    with open(out, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w") as tar:
        for f in sorted(p for p in run_dir.rglob("*") if p.is_file()):
            if not skipped(repo_path(f)):
                tar.add(f, arcname=repo_path(f))
    return out


def unpack(archive: Path, root: Path) -> list[str]:
    """Extract a snapshot into ``root`` (the project folder); members outside data/runs/ or with links are refused
    (tarfile's "data" filter: no absolute paths, no ``..``)."""
    with tarfile.open(archive, "r:gz") as tar:
        names = tar.getnames()
        bad = [n for n in names if not n.startswith("data/runs/")]
        if bad:
            raise ValueError(f"{archive}: members outside data/runs/: {bad[:3]}")
        tar.extractall(root, filter="data")
    return names
