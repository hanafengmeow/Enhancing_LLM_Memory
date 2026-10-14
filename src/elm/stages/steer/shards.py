"""The score path's storage: rows appended in shards under ``scores/`` (one file per layer and position of
the settings, plus ``baseline.jsonl``), and ``scores/index.json`` written at the end (every shard's rows,
bytes and sha256). A screen writes millions of rows (about 11 GB; data.md: every raw measurement is kept),
so nothing here holds them: the resume scans the shards once for the (paper, setting) pairs already
written, cutting a torn last line off a shard, and the index streams each shard once more.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ...common.files import nan_to_none, write_json_atomic
from .results import (BASELINE, INDEX_KEYS, SCORE_KEYS, SCORES_DIR, SCORES_INDEX_FILE, SHARD_SUFFIX, iter_shard,
                      list_shards, shard_name)
from .settings import NONE, Setting


class ScoreStore:
    """The shards of one run: ``done`` (the resume), ``append`` (rows of any settings, sorted into their
    shards) and ``write_index``. ``settings`` are the run's settings (the baseline has no setting)."""

    def __init__(self, run_dir: str | Path, settings: list[Setting]):
        self.run_dir = Path(run_dir)
        self.dir = self.run_dir / SCORES_DIR
        self.dir.mkdir(parents=True, exist_ok=True)
        self.shard_of: dict[str, str] = {BASELINE: shard_name(None, None)}
        self.meta: dict[str, tuple[int, str]] = {shard_name(None, None): (-1, NONE)}
        for s in settings:
            shard = shard_name(s.layer, s.position)
            self.shard_of[s.setting_id] = shard
            self.meta[shard] = (s.layer, s.position)

    def file(self, shard: str) -> Path:
        return self.dir / f"{shard}{SHARD_SUFFIX}"

    def done(self) -> set[tuple[str, str]]:
        """The (paper_id, setting_id) pairs already written, shard by shard; a torn last line per shard
        is cut off and its row redone. Ids are shared between pairs, so the set stays small."""
        ids = {sid: sid for sid in self.shard_of}
        papers: dict[str, str] = {}
        out: set[tuple[str, str]] = set()
        for f in list_shards(self.run_dir):
            for r in iter_shard(f, repair=True):
                pid = papers.setdefault(r["paper_id"], r["paper_id"])
                out.add((pid, ids.get(r["setting_id"], r["setting_id"])))
        return out

    def append(self, rows: list[dict]) -> None:
        """Append rows (SCORE_KEYS) to the shard of their setting."""
        by_shard: dict[str, list[dict]] = {}
        for r in rows:
            by_shard.setdefault(self.shard_of[r["setting_id"]], []).append(r)
        for shard, group in by_shard.items():
            with open(self.file(shard), "a", encoding="utf-8") as f:
                for r in group:
                    f.write(json.dumps(nan_to_none(r), ensure_ascii=False) + "\n")

    def write_index(self) -> dict:
        """scores/index.json from the shards on disk (each streamed once for its row count and sha256)."""
        shards = []
        for f in list_shards(self.run_dir):
            n, size, h = 0, 0, hashlib.sha256()
            with open(f, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    n += block.count(b"\n")
                    size += len(block)
                    h.update(block)
            layer, position = self.meta.get(f.stem, (None, None))
            shards.append(dict(zip(INDEX_KEYS, (f.stem, f"{SCORES_DIR}/{f.name}", layer, position, n, size, h.hexdigest()))))
        index = {"n_rows": sum(s["n_rows"] for s in shards), "n_shards": len(shards), "columns": list(SCORE_KEYS), "shards": shards}
        write_json_atomic(self.dir / SCORES_INDEX_FILE, index)
        return index
