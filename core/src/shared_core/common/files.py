"""Small file helpers: JSON lines (plain, or gzip-compressed once their run is complete), NaN-free records, a stored
value read as a float, sha256, atomic text, JSON and tensor writes, evenly spaced indexes, a checked tar.gz archive of
JSON files."""

from __future__ import annotations

import gzip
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


GZ_SUFFIX = ".gz"   # a row file compressed once its run is complete: <name>.jsonl.gz next to where <name>.jsonl was


def compressed_path(p: str | Path) -> Path:
    """``answers.jsonl`` -> ``answers.jsonl.gz``."""
    p = Path(p)
    return p.with_name(p.name + GZ_SUFFIX)


def stored_path(p: str | Path) -> Path:
    """The file a JSON-lines name is stored as: the plain file when it exists, else its compressed copy when that
    exists (``compress_jsonl``), else the plain name (missing)."""
    p = Path(p)
    return compressed_path(p) if not p.exists() and compressed_path(p).exists() else p


def iter_lines(p: str | Path):
    """The lines (bytes, with their newline) of a JSON-lines file stored plain or compressed (``stored_path``),
    streamed; nothing if neither exists."""
    s = stored_path(p)
    if not s.exists():
        return
    with (gzip.open(s, "rb") if s.name.endswith(GZ_SUFFIX) else open(s, "rb")) as f:
        yield from f


def compress_jsonl(p: str | Path) -> Path:
    """Compress a complete JSON-lines file of a finished run into ``<name>.gz`` (streamed, through a temporary file
    and a rename, so a killed process never leaves half a file) and remove the plain one; the readers of this module
    find either (``stored_path``). A file with a torn last line is refused: it belongs to a run still being written.
    Returns the compressed file (also when it was compressed before). The gzip header holds no time and no file name
    (mtime 0, as offsite/local.pack writes its snapshots), so the same rows give the same bytes and sha256 whenever and
    in whatever process they are compressed, with the same zlib (the deflate stream is zlib's: 1.2.12 on the laptop on
    2026-11-13; the cluster's not checked) (user, 2026-11-13); a stored .gz is never rewritten here."""
    p, gz = Path(p), compressed_path(p)
    if not p.exists():
        if gz.exists():
            return gz
        raise FileNotFoundError(p)
    if torn_tail_bytes(p):
        raise ValueError(f"{p} ends in a torn line: a run still being written is never compressed")
    tmp = temp_file_for(gz)
    try:
        with open(p, "rb") as src, open(tmp, "wb") as raw, \
                gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6) as dst:
            for block in iter(lambda: src.read(1 << 20), b""):
                dst.write(block)
        os.replace(tmp, gz)
    finally:
        tmp.unlink(missing_ok=True)                    # a failed write (a full disk) leaves no half file
    p.unlink()
    return gz


def iter_jsonl_resume(p: str | Path, repair: bool = False):
    """The complete rows of a JSON-lines file a run appends to, streamed (a file of several GB never sits in
    memory). A torn last line (the process was killed in the middle of a write: the last line has no newline)
    is left out with a note; with ``repair`` it is also cut off the file, so the next append starts on a clean
    line and that row is redone (a writer's resume; a reader of a finished run never repairs). A broken line
    elsewhere is corruption and raises. Nothing if the file does not exist. A file compressed when its run was
    complete (``compress_jsonl``) is read the same way; it has no torn line, and ``repair`` does not apply."""
    p = Path(p)
    if not p.exists() and compressed_path(p).exists():
        for n, line in enumerate((ln for ln in iter_lines(p) if ln.strip()), 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{compressed_path(p)}: line {n} is not valid JSON: {e}") from None
        return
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


def float_or_nan(v, bool_counts: bool = True) -> float:
    """A value read back from a row or a JSON file as a float: None, missing or text that is no number -> NaN; a bool ->
    1.0 / 0.0 (a yes/no metric of an answer row, e.g. ``exact``), or NaN with ``bool_counts`` False (a value that must
    be a number, e.g. a kept setting's ``effect``)."""
    if v is None or (isinstance(v, bool) and not bool_counts):
        return math.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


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


def save_tensor_atomic(p: str | Path, data) -> Path:
    """``torch.save`` of ``data`` through a hidden temporary file of this process and a rename (``temp_file_for``), so
    a killed process never leaves half a tensor file and a failed save leaves no temporary one (removed in
    ``finally``). The one owner of a tensor file write: the vectors stage's differences and vectors, E6's states."""
    import torch            # here only: the plumbing of every other file needs no torch

    p = Path(p)
    tmp = temp_file_for(p)
    try:
        torch.save(data, tmp)
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()
    return p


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
