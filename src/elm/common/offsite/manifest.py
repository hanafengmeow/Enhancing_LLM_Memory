"""data/offsite.csv: one row per object uploaded to the Hugging Face backup (docs/offsite_data.md).

Two kinds of object. A ``file`` is a file of a complete run that is not in git (git-ignored, such as a vectors run's
diffs_c1.pt, or too big for GitHub, such as a gap run's candidate_logp.jsonl); it is stored at the same path as in
the repository (``data/runs/...``), so it is fetched back to where the code reads it. A ``snapshot`` is a run folder
that is not complete (an unfinished steer run's shard folder), packed as one .tar.gz under
``<snapshots>/<date>/<its path>.tar.gz``: a finished run never changes, an unfinished one does, so each backup of it
is a new snapshot and none is replaced.

An object is uploaded once: a second backup of the same path with the same sha256 is skipped, with another sha256 it
is refused (``add``), so nothing on Hugging Face is ever overwritten.
"""

from __future__ import annotations

import csv
import io
from dataclasses import astuple, dataclass, fields
from pathlib import Path

from ..files import write_text_atomic

FILE, SNAPSHOT = "file", "snapshot"
KINDS = (FILE, SNAPSHOT)


@dataclass(frozen=True)
class Entry:
    path: str        # in the repository: the file (kind file) or the run folder (kind snapshot), e.g. data/runs/gap/<run>/x
    kind: str        # file | snapshot
    bytes: int       # of the uploaded object (the file, or the .tar.gz)
    sha256: str      # of the uploaded object
    hf_path: str     # in the Hugging Face repository
    uploaded: str    # YYYY-MM-DD


COLUMNS = tuple(f.name for f in fields(Entry))


class ManifestError(ValueError):
    """The manifest is malformed, or an upload would replace an object already there."""


def hf_path_of(path: str, kind: str, date: str, snapshots: str) -> str:
    """Where an object goes on Hugging Face: a file at its repository path, a snapshot under <snapshots>/<date>/."""
    if kind not in KINDS:
        raise ManifestError(f"kind must be one of {KINDS}, got {kind!r}")
    return path if kind == FILE else f"{snapshots}/{date}/{path}.tar.gz"


def read(manifest: str | Path) -> list[Entry]:
    """The rows of the manifest ([] when it does not exist yet)."""
    f = Path(manifest)
    if not f.exists():
        return []
    rows = list(csv.DictReader(io.StringIO(f.read_text(encoding="utf-8"))))
    if rows and tuple(rows[0]) != COLUMNS:
        raise ManifestError(f"{f}: columns {tuple(rows[0])}, expected {COLUMNS}")
    out = []
    for i, r in enumerate(rows, start=2):
        if r["kind"] not in KINDS or not r["sha256"] or not r["hf_path"]:
            raise ManifestError(f"{f} line {i}: bad row {r}")
        out.append(Entry(r["path"], r["kind"], int(r["bytes"]), r["sha256"], r["hf_path"], r["uploaded"]))
    seen = [e.hf_path for e in out]
    if len(seen) != len(set(seen)):
        raise ManifestError(f"{f}: an hf_path appears twice")
    return out


def write(manifest: str | Path, entries: list[Entry]) -> None:
    """Write every row, sorted by hf_path (atomic)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLUMNS)
    for e in sorted(entries, key=lambda e: e.hf_path):
        w.writerow(astuple(e))
    write_text_atomic(Path(manifest), buf.getvalue())


def find(entries: list[Entry], hf_path: str) -> Entry | None:
    return next((e for e in entries if e.hf_path == hf_path), None)


def add(entries: list[Entry], new: Entry) -> tuple[list[Entry], bool]:
    """``(entries, added)``: the new row appended; ``added`` False when the same object (hf_path and sha256) is
    already listed. Another sha256 at the same hf_path is refused: an uploaded object is never replaced."""
    old = find(entries, new.hf_path)
    if old is None:
        return [*entries, new], True
    if old.sha256 != new.sha256:
        why = ("this run folder changed since today's snapshot: back it up again on another day" if new.kind == SNAPSHOT
               else "a finished run's file changed, which must not happen")
        raise ManifestError(f"{new.hf_path} is already backed up with another sha256 ({old.sha256[:12]}, uploaded "
                            f"{old.uploaded}; now {new.sha256[:12]}): {why}")
    return entries, False


def merge(entries: list[Entry], on_disk: list[Entry]) -> list[Entry]:
    """The union of this backup's rows and the rows ``on_disk`` now (another backup may have added rows since
    this one read the file): one row per hf_path. An hf_path listed in both with another sha256 is refused, so
    neither list is ever written over the other."""
    out = list(on_disk)
    for e in entries:
        old = find(out, e.hf_path)
        if old is None:
            out.append(e)
        elif old.sha256 != e.sha256:
            raise ManifestError(f"{e.hf_path}: the manifest on disk lists it with sha256 {old.sha256[:12]} (uploaded "
                                f"{old.uploaded}), this backup with {e.sha256[:12]}: two backups disagree on one object; "
                                "nothing was written")
    return out


def of_run(entries: list[Entry], run_path: str) -> list[Entry]:
    """The rows that belong to one run folder (its files, or its snapshots), given as a repository path."""
    run_path = run_path.rstrip("/")
    return [e for e in entries if e.path == run_path or e.path.startswith(run_path + "/")]
