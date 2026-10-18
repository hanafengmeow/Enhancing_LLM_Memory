"""Sharding a GPU stage over several jobs that run at the same time: naming a shard and taking its papers. Merging
the shards back into one run: common/shard_merge.py.

A stage whose papers are independent (filter's measure path, gap, steer) takes ``--shard K/N`` (1-based, N >= 2):
shard K works on papers K, K+N, K+2N, ... of the stage's paper list AFTER every other selection (``take_shard``,
so every shard spans every citation bin) and writes its own run folder ``<date>_<model>_<tag>.shard<K>of<N>/``
(``shard_tag``) whose run.json carries ``shard: {k, n}`` (SHARD_FIELD); complete when its own rows are done, but
never an upstream (upstream.check_upstream refuses it): the shards are merged first (shard_merge.merge_shards,
which writes ``shards: [refs]``, SHARDS_FIELD, into the merged run's run.json).
"""

from __future__ import annotations

import re
from pathlib import Path

from .config import ConfigError

SHARD_FIELD = "shard"                # run.json and settings of a shard run: {"k": K, "n": N}; None in any other run
SHARDS_FIELD = "shards"              # run.json of a merged run: the references of the shard runs it was merged from
SHARD_SUFFIX = re.compile(r"\.shard(\d+)of(\d+)$")


# ── naming and taking a shard ────────────────────────────────────────────────

def parse_shard(text: str) -> tuple[int, int]:
    """``"2/3"`` -> (2, 3): shard K of N, 1 <= K <= N, N >= 2; anything else is refused (ConfigError)."""
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", str(text))
    if not m:
        raise ConfigError(f"--shard takes K/N, e.g. 2/3 (shard 2 of 3); got {text!r}")
    k, n = int(m.group(1)), int(m.group(2))
    if n < 2 or not 1 <= k <= n:
        raise ConfigError(f"--shard K/N needs N >= 2 (one shard is an unsharded run) and 1 <= K <= N; got {text!r}")
    return k, n


def shard_tag(tag: str, shard: tuple[int, int] | None) -> str:
    """The tag of shard K of N: ``<tag>.shard<K>of<N>`` (the stage adds it, never the user); ``tag`` unchanged
    without a shard. A tag that already carries a shard suffix is refused."""
    if SHARD_SUFFIX.search(tag):
        raise ConfigError(f"the tag {tag!r} already names a shard: give the plain tag, --shard K/N adds the suffix")
    if shard is None:
        return tag
    k, n = shard
    return f"{tag}.shard{k}of{n}"


def shard_dir(out_dir: str | Path, k: int, n: int) -> Path:
    """The folder of shard K of N next to the merged run's folder ``out_dir``."""
    out_dir = Path(out_dir)
    return out_dir.with_name(shard_tag(out_dir.name, (k, n)))


def shard_of_name(name: str) -> tuple[int, int] | None:
    """(K, N) when a run folder's name ends in ``.shard<K>of<N>``, else None."""
    m = SHARD_SUFFIX.search(name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def plain_name(name: str) -> str:
    """A run folder's name without its ``.shard<K>of<N>`` suffix (the merged run's name); unchanged without one."""
    return SHARD_SUFFIX.sub("", name)


def shard_card(shard: tuple[int, int] | None) -> dict | None:
    """The run.json / settings value of a shard: ``{"k": K, "n": N}``, or None."""
    return None if shard is None else {"k": int(shard[0]), "n": int(shard[1])}


def shard_of_card(card: dict | None) -> tuple[int, int] | None:
    """(K, N) of a shard run's card, else None."""
    s = (card or {}).get(SHARD_FIELD)
    return (int(s["k"]), int(s["n"])) if s else None


def take_shard(items: list, shard: tuple[int, int] | None) -> list:
    """Items K-1, K-1+N, K-1+2N, ... (0-based) of ``items`` for shard K of N: every shard spans the whole list (the
    papers are stored bin by bin, so each shard holds papers of every citation bin); unchanged without a shard."""
    if shard is None:
        return list(items)
    k, n = shard
    return list(items)[k - 1::n]
