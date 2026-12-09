"""upstream.py: a later step reads every shard of a run once, and refuses shards that differ, overlap or miss a text."""

import json

import pytest

pytest.importorskip("torch")

from shared_core.common.runs import UpstreamError, read_run_card, write_run_card   # noqa: E402

from popqa.common.upstream import read_rows, shard_runs                 # noqa: E402
from popqa.greedy.pipeline import run_greedy                              # noqa: E402

GREEDY = dict(description="t", step="greedy", model="qwen3-32b", prompt="open_question.json", tag="g", batch_size=2,
              max_new_tokens=3)


@pytest.fixture
def shards(inputs, exp_file, tiny_model, tokenizer):
    return [run_greedy(exp_file("greedy_t.yaml", GREEDY), limit=5, shard=(k, 2), model=tiny_model, tokenizer=tokenizer)
            for k in (1, 2)]


def test_the_shards_together_hold_every_text_once(shards):
    rows, texts, runs = read_rows("greedy", "qwen3-32b", "g-smoke5", 2, "greedy.jsonl", key=lambda r: r["text_id"])
    assert runs == shards and sorted(r["text_id"] for r in rows) == sorted(t["text_id"] for t in texts) and len(texts) == 5


def test_shards_with_other_settings_are_refused(shards):
    card = read_run_card(shards[1])
    (shards[1] / "run.json").write_text(json.dumps({**card, "settings": {**card["settings"], "max_new_tokens": 99}}))
    with pytest.raises(UpstreamError, match="differ"):
        read_rows("greedy", "qwen3-32b", "g-smoke5", 2, "greedy.jsonl", key=lambda r: r["text_id"])


def test_a_missing_rows_file_is_refused(shards):
    (shards[0] / "greedy.jsonl.gz").unlink()
    with pytest.raises(UpstreamError, match="fetch"):
        read_rows("greedy", "qwen3-32b", "g-smoke5", 2, "greedy.jsonl", key=lambda r: r["text_id"])


def test_a_text_in_two_shards_or_none_is_refused(shards):
    import gzip
    rows0 = [json.loads(l) for l in gzip.open(shards[0] / "greedy.jsonl.gz", "rt")]
    rows1 = [json.loads(l) for l in gzip.open(shards[1] / "greedy.jsonl.gz", "rt")]
    with gzip.open(shards[1] / "greedy.jsonl.gz", "wt") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows1 + rows0[:1]))
    with pytest.raises(UpstreamError, match="two shards"):
        read_rows("greedy", "qwen3-32b", "g-smoke5", 2, "greedy.jsonl", key=lambda r: r["text_id"])
    with gzip.open(shards[1] / "greedy.jsonl.gz", "wt") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows1[1:]))
    with pytest.raises(UpstreamError, match="no row"):
        read_rows("greedy", "qwen3-32b", "g-smoke5", 2, "greedy.jsonl", key=lambda r: r["text_id"])


def test_an_incomplete_shard_is_not_read(shards):
    card = read_run_card(shards[0])
    (shards[0] / "run.json").write_text(json.dumps({**card, "status": "started"}))
    with pytest.raises(UpstreamError):
        shard_runs("greedy", "qwen3-32b", "g-smoke5", 2)
