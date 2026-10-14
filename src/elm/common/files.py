"""Small file helpers: JSON lines, NaN-free records, sha256, atomic JSON writes, evenly spaced indexes,
a checked tar.gz archive of JSON files."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tarfile
from pathlib import Path


def read_jsonl(p: str | Path) -> list[dict]:
    """Every non-empty line of a JSON-lines file as a dict; [] if the file does not exist."""
    p = Path(p)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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


def write_json_atomic(p: Path, data: dict) -> None:
    """Write JSON to a temporary file first, then rename it, so a crash never leaves half a file."""
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def pack_raw(out_dir: str | Path, files: list[Path], name: str = "raw.tar.gz") -> dict:
    """Pack JSON files (e.g. the raw responses of one run) into ``<out_dir>/<name>`` as ``raw/<file>``
    and check the archive (every member present and readable as JSON). The files themselves are
    left where they are (a resume cache needs them)."""
    out_dir = Path(out_dir)
    out, tmp = out_dir / name, out_dir / (name + ".tmp")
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
