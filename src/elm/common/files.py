"""Small file helpers: JSON lines, NaN-free records, sha256, atomic text and JSON writes, evenly spaced indexes,
a checked tar.gz archive of JSON files."""

from __future__ import annotations

import hashlib
import json
import math
import os
import socket
import tarfile
from pathlib import Path


def read_jsonl(p: str | Path) -> list[dict]:
    """Every non-empty line of a JSON-lines file as a dict; [] if the file does not exist."""
    p = Path(p)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl_resume(p: str | Path, repair: bool = False):
    """The complete rows of a JSON-lines file a run appends to, streamed (a file of several GB never sits in
    memory). A torn last line (the process was killed in the middle of a write: the last line has no newline)
    is left out with a note; with ``repair`` it is also cut off the file, so the next append starts on a clean
    line and that row is redone (a writer's resume; a reader of a finished run never repairs). A broken line
    elsewhere is corruption and raises. Nothing if the file does not exist."""
    p = Path(p)
    if not p.exists():
        return
    keep, n = 0, 0
    with open(p, "rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break                                   # the torn tail: everything before it is kept
            keep += len(line)
            if line.strip():
                n += 1
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{p}: line {n} is not valid JSON: {e}") from None
    size = p.stat().st_size
    if keep < size:
        print(f"[resume] {p.name}: a torn last line ({size - keep} bytes) is left out"
              + ("; cut off the file, its row is redone" if repair else ""))
        if repair:
            with open(p, "r+b") as f:
                f.truncate(keep)


def torn_tail_bytes(p: str | Path) -> int:
    """The bytes of a torn last line of a JSON-lines file (no newline at the end: a write cut short), 0 when the
    file ends cleanly or does not exist. A reader that must not silently drop a row (the merge of shards) checks
    this before reading the file whole."""
    p = Path(p)
    if not p.exists() or p.stat().st_size == 0:
        return 0
    with open(p, "rb") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return 0
        size = f.tell()
        f.seek(0)
        return size - (f.read().rfind(b"\n") + 1)


def read_jsonl_resume(p: str | Path) -> list[dict]:
    """The complete rows of a JSON-lines file a run appends to, for a resume: ``iter_jsonl_resume`` with
    ``repair`` (the torn last line is cut off the file). [] if the file does not exist."""
    return list(iter_jsonl_resume(p, repair=True))


def jsonl_line(record: dict) -> str:
    """One line of a JSON-lines file a run appends to: NaN written as null (``nan_to_none``), non-ASCII kept,
    the newline that marks the row complete (a line without it is a torn tail, see ``iter_jsonl_resume``)."""
    return json.dumps(nan_to_none(record), ensure_ascii=False) + "\n"


def write_jsonl(p: str | Path, records) -> Path:
    """Write the records, one JSON object per line (non-ASCII characters kept as they are)."""
    p = Path(p)
    with open(p, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return p


def nan_to_none(d: dict) -> dict:
    """NaN is not valid JSON; write null instead (e.g. HR4 with no names)."""
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}


def sha256_file(file: str | Path) -> str:
    h = hashlib.sha256()
    with open(file, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def temp_file_for(p: Path) -> Path:
    """The temporary file of an atomic write of ``p``: ``.<name>.<host>.<pid>.tmp`` in the same folder (a rename
    stays on one file system). The host keeps two jobs on two nodes with the same pid apart, and the leading dot
    and the ``.tmp`` end make the ``data/**/.*.tmp`` rule of .gitignore keep a file left by a killed process out
    of git."""
    host = socket.gethostname().split(".")[0] or "host"
    return p.with_name(f".{p.name}.{host}.{os.getpid()}.tmp")


def write_text_atomic(p: Path, text: str) -> None:
    """Write through a hidden temporary file of this process and a rename, so another process (a second job
    in the same clone) never reads half a file and a crash never leaves one."""
    tmp = temp_file_for(p)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def write_json_atomic(p: Path, data: dict) -> None:
    """Write JSON through a hidden temporary file of this process and a rename (``temp_file_for``), so a crash
    never leaves half a file."""
    tmp = temp_file_for(p)
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def pack_raw(out_dir: str | Path, files: list[Path], name: str = "raw.tar.gz") -> dict:
    """Pack JSON files (e.g. the raw responses of one run) into ``<out_dir>/<name>`` as ``raw/<file>``
    and check the archive (every member present and readable as JSON). The files themselves are
    left where they are (a resume cache needs them)."""
    out_dir = Path(out_dir)
    out = out_dir / name
    tmp = temp_file_for(out)
    files = sorted(set(files))
    with tarfile.open(tmp, "w:gz") as tar:
        for f in files:
            tar.add(f, arcname=f"raw/{f.name}")
    n = 0
    with tarfile.open(tmp, "r:gz") as tar:
        for m in tar:
            json.loads(tar.extractfile(m).read())
            n += 1
    if n != len(files):
        tmp.unlink()
        raise RuntimeError(f"raw archive check failed: {n} members, expected {len(files)}")
    tmp.replace(out)
    return {"file": name, "n_files": n, "bytes": out.stat().st_size, "sha256": sha256_file(out), "verified": True}


def spaced_indexes(n: int, limit: int | None) -> list[int]:
    """``limit`` indexes spread evenly over ``range(n)``, first and last included.

    The papers are stored bin by bin (fewest citations first), so "the first
    N" would all come from the lowest bin. Evenly spaced papers touch low,
    middle and high bins. No randomness: the same N always gives the same
    papers. ``limit = 1`` gives the middle paper.
    """
    if not limit or limit >= n:
        return list(range(n))
    if limit == 1:
        return [n // 2]
    return sorted({round(i * (n - 1) / (limit - 1)) for i in range(limit)})
