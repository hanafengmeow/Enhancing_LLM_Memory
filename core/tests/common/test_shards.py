"""Sharding (shared_core.common.shards): --shard K/N parsed and refused, the shard's tag and folder, the paper share (every
citation bin in every shard). The merge: test_shard_merge.py."""

import pytest

from shared_core.common import shards  # noqa: E402
from shared_core.common.config import ConfigError  # noqa: E402

PAPERS = [f"p{i}" for i in range(10)]


def test_parse_shard():
    assert shards.parse_shard("2/3") == (2, 3) and shards.parse_shard(" 1 / 2 ") == (1, 2)
    for bad, msg in (("0/3", "1 <= K <= N"), ("4/3", "1 <= K <= N"), ("1/1", "N >= 2"), ("x", "K/N"), ("2", "K/N")):
        with pytest.raises(ConfigError, match=msg):
            shards.parse_shard(bad)


def test_the_shard_s_tag_folder_and_card():
    assert shards.shard_tag("v3-measure", (2, 3)) == "v3-measure.shard2of3" and shards.shard_tag("v3-measure", None) == "v3-measure"
    with pytest.raises(ConfigError, match="already names a shard"):
        shards.shard_tag("v3-measure.shard1of3", (1, 3))
    d = shards.shard_dir("/x/2026-10-16_qwen3-32b_v3-measure", 3, 4)
    assert d.name == "2026-10-16_qwen3-32b_v3-measure.shard3of4" and str(d.parent) == "/x"
    assert shards.shard_of_name(d.name) == (3, 4) and shards.shard_of_name("2026-10-16_m_full") is None
    assert shards.plain_name(d.name) == "2026-10-16_qwen3-32b_v3-measure" and shards.plain_name("a_b_c") == "a_b_c"
    assert shards.shard_card((1, 2)) == {"k": 1, "n": 2} and shards.shard_card(None) is None
    assert shards.shard_of_card({"shard": {"k": 2, "n": 5}}) == (2, 5) and shards.shard_of_card({"shard": None}) is None
    assert shards.shard_of_card(None) is None


def test_every_shard_spans_every_citation_bin():
    """The papers are stored bin by bin; shard K takes papers K, K+N, ... so each shard holds papers of every bin
    (13 bins of 3 papers, 3 shards: each shard gets one paper of every bin)."""
    assert shards.take_shard(list(range(10)), (1, 3)) == [0, 3, 6, 9]
    assert shards.take_shard(list(range(10)), (2, 3)) == [1, 4, 7] and shards.take_shard(list(range(10)), (3, 3)) == [2, 5, 8]
    assert shards.take_shard(list(range(4)), None) == [0, 1, 2, 3]
    papers = [{"bin": b, "i": i} for b in range(13) for i in range(3)]
    for k in (1, 2, 3):
        part = shards.take_shard(papers, (k, 3))
        assert len(part) == 13 and sorted(p["bin"] for p in part) == list(range(13))
    together = [p for k in (1, 2, 3) for p in shards.take_shard(papers, (k, 3))]
    assert sorted(together, key=lambda p: (p["bin"], p["i"])) == papers              # every paper exactly once
