"""What is backed up, target by target, and the packing of snapshots (docs/offsite_data.md).

A target is a run folder (named by its run reference below data/runs/, e.g. ``gap/<run id>``) or one of the other
parts of data/ that git holds (named by its path: ``data/prepared``, ``data/external``, ``data/splits/<name>``, and
``data/_top`` for the files directly in data/, such as INDEX.md and offsite.csv). User, 2026-10-20: every run
folder whole, and everything of data/ that is in git.

What never changes is backed up file by file, at its repository path: a complete run (run.json ``status: complete``),
every file of it, in git or not; a split (frozen once a run used it, data.md); data/external (read only). What may
change is backed up whole as one snapshot per backup: a run folder that is not complete (an unfinished steer run's
shard, an old partial run), data/prepared (rebuilt only on purpose), the files directly in data/. Of the parts other
than runs, only what git tracks is backed up (the unpacked co-author caches in data/prepared are git-ignored copies
of the .tar.gz parts that are in git). A complete run whose not_in_git.txt names a file missing here is refused: this
clone holds only part of it. Leftovers of a killed write (``.*.tmp``) and __pycache__ are never backed up.
"""

from __future__ import annotations

import gzip
import tarfile
from dataclasses import dataclass
from pathlib import Path

from ..config import data_root, experiment
from ..git.git_cli import tracked_files
from ..runs import is_finished, resolve_run
from ..upstream import files_not_in_git
from .manifest import FILE, SNAPSHOT

def repo() -> Path:
    """The repository whose <experiment>/data/ is used: the parent of config.data_root() (the clone, in a job)."""
    return data_root().resolve().parent


def data_dir() -> str:
    return f"{experiment()}/data"                # e.g. gen_select/data: every path here is under it


def top() -> str:
    return f"{data_dir()}/_top"                  # the files directly in <experiment>/data/ (offsite.csv)


def inputs() -> str:
    return f"{data_dir()}/inputs"                # the copied inputs and their manifest.csv


@dataclass(frozen=True)
class LocalObject:
    kind: str                 # file | snapshot
    path: str                 # repository path: the file, the run folder, or the data/ target (data/_top)
    files: tuple[Path, ...]   # the file itself (kind file), or the files packed into the snapshot


def repo_path(p: str | Path) -> str:
    """``p`` relative to the repository, posix: gen_select/data/runs/..., so it never meets a path of CAA's data/."""
    return Path(p).resolve().relative_to(repo()).as_posix()


def skipped(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return "__pycache__" in rel.split("/") or (name.startswith(".") and name.endswith(".tmp"))


def run_files(run_dir: Path) -> list[Path]:
    """Every file of the run folder that is backed up, in path order."""
    return sorted(f for f in run_dir.rglob("*") if f.is_file() and not skipped(repo_path(f)))


def tracked(path: str) -> list[Path]:
    """The files git tracks under ``path`` (a repository path), in path order."""
    names = tracked_files(repo(), path)
    if names is None:
        raise ValueError(f"{repo()} is not a git repository: the parts of data/ other than runs are chosen by git")
    return [repo() / n for n in sorted(names) if not skipped(n)]


def data_targets() -> list[str]:
    """The parts of <experiment>/data/ other than runs, as targets: the files directly in it, and inputs/."""
    return [top(), inputs()]


def is_data_target(ref: str) -> bool:
    return ref == data_dir() or (ref.startswith(data_dir() + "/") and not ref.startswith(data_dir() + "/runs/"))


def target_path(ref: str) -> str:
    """The repository path of a target: its run folder, or the data/ path itself."""
    return ref if is_data_target(ref) else repo_path(resolve_run(ref))


def objects_of_run(ref: str) -> list[LocalObject]:
    run_dir = resolve_run(ref)
    if not run_dir.is_dir():
        raise ValueError(f"no run folder {ref} here ({run_dir})")
    if not is_finished(run_dir):
        return [LocalObject(SNAPSHOT, repo_path(run_dir), tuple(run_files(run_dir)))]
    missing = [f for f in files_not_in_git(run_dir) if not (run_dir / f).exists()]
    if missing:
        raise ValueError(f"{ref}: {', '.join(missing)} (not in git) missing here: back this run up where it was made")
    return [LocalObject(FILE, repo_path(f), (f,)) for f in run_files(run_dir)]


def objects_of_data(ref: str) -> list[LocalObject]:
    if ref == top():
        files = [f for f in tracked(data_dir()) if f.parent == repo() / data_dir()]
        return [LocalObject(SNAPSHOT, top(), tuple(files))] if files else []
    if ref == inputs():
        return [LocalObject(FILE, repo_path(f), (f,)) for f in tracked(ref)]
    raise ValueError(f"{ref}: not a part of {data_dir()}/ that is backed up (one of {', '.join(data_targets())})")


def objects_of(ref: str) -> list[LocalObject]:
    """What of target ``ref`` is backed up (module docstring). ValueError when it does not exist or is incomplete."""
    return objects_of_data(ref) if is_data_target(ref) else objects_of_run(ref)


def pack(files: tuple[Path, ...] | list[Path], out: Path) -> Path:
    """The files as one .tar.gz whose members carry their repository paths (data/...), so ``unpack`` into the
    project folder puts them back where they were."""
    out.parent.mkdir(parents=True, exist_ok=True)
    # gzip's header without a time or a name, and the members in sorted order: unchanged files pack to the same
    # bytes, so backing them up twice on one day is recognised by the sha256 (manifest.add).
    with open(out, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w") as tar:
        for f in sorted(files):
            tar.add(f, arcname=repo_path(f))
    return out


def unpack(archive: Path, root: Path) -> tuple[list[str], list[str]]:
    """Extract a snapshot into ``root`` (the project folder): ``(extracted, already there)``. A member whose file
    exists is never replaced; members outside <experiment>/data/, or links, are refused (tarfile's "data" filter)."""
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        bad = [m.name for m in members if not m.name.startswith(data_dir() + "/")]
        if bad:
            raise ValueError(f"{archive}: members outside {data_dir()}/: {bad[:3]}")
        here = [m for m in members if (root / m.name).exists()]
        new = [m for m in members if m not in here]
        tar.extractall(root, members=new, filter="data")
    return [m.name for m in new], [m.name for m in here]
