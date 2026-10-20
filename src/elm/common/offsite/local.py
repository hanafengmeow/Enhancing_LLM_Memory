"""What of a run is backed up, and the packing of an unfinished run folder (docs/offsite_data.md).

The whole run folder is backed up, its files in git included, so the Hugging Face copy holds every result without
git (user, 2026-10-20). A complete run (run.json ``status: complete``) never changes: its files are backed up one by
one, at their repository path. Any other run folder (an unfinished steer run's shard, an old partial run) may still
change, so it is backed up whole as one snapshot. A complete run whose not_in_git.txt names a file missing here is
refused: this clone holds only part of it (back it up where it was made). Leftovers of a killed write (``.*.tmp``,
common/files.temp_file_for) and __pycache__ are never backed up.
"""

from __future__ import annotations

import gzip
import tarfile
from dataclasses import dataclass
from pathlib import Path

from ..config import data_root
from ..runs import is_finished, resolve_run
from ..upstream import files_not_in_git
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


def run_files(run_dir: Path) -> list[Path]:
    """Every file of the run folder that is backed up, in path order."""
    return sorted(f for f in run_dir.rglob("*") if f.is_file() and not skipped(repo_path(f)))


def objects_of_run(ref: str) -> list[LocalObject]:
    """What of run ``ref`` (``gap/<run id>``, ``steer/<run id>.shard1of4``) is backed up: every file of a complete
    run, or the whole folder of any other run as one snapshot. ValueError when the folder does not exist or a file
    its not_in_git.txt names is not here."""
    run_dir = resolve_run(ref)
    if not run_dir.is_dir():
        raise ValueError(f"no run folder {ref} here ({run_dir})")
    if not is_finished(run_dir):
        return [LocalObject(SNAPSHOT, repo_path(run_dir), run_dir)]
    missing = [f for f in files_not_in_git(run_dir) if not (run_dir / f).exists()]
    if missing:
        raise ValueError(f"{ref}: {', '.join(missing)} (not in git) missing here: back this run up where it was made")
    return [LocalObject(FILE, repo_path(f), f) for f in run_files(run_dir)]


def pack(run_dir: Path, out: Path) -> Path:
    """The run folder as one .tar.gz whose members carry their repository paths (data/runs/...), so ``unpack`` into
    the project folder puts them back where they were."""
    out.parent.mkdir(parents=True, exist_ok=True)
    # gzip's header without a time or a name, and the members in sorted order: an unchanged folder packs to the same
    # bytes, so backing it up twice on one day is recognised by its sha256 (manifest.add).
    with open(out, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w") as tar:
        for f in run_files(run_dir):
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
