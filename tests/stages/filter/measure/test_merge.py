"""A measure run in three shards merged back (elm.stages.filter.measure.merge) equals the unsharded run on the tiny
random model: every content column of the three row files row for row (only ``batch_id`` of the open and noise rows
differs: the batch inside the shard), bin_table.csv and README.md byte for byte; the shard folders stay; a shard
run with another setting is refused, and a shard run is refused as an upstream. The multiple choice runs one order
per forward pass here: the tiny random model spreads its letter probabilities almost evenly (about 1e-5 each), so
a batch of other prompts (other padding) can flip ``chosen``; on the real model a flip is what base.yaml
``batching.same_letter_min`` bounds, and the merge cannot undo it (the shard's batches are the ones that ran)."""

import pytest

torch = pytest.importorskip("torch")

from elm.authorship.papers import load_candidate_papers  # noqa: E402
from elm.common import runs, upstream  # noqa: E402
from elm.common.config import prepared_dir  # noqa: E402
from elm.common.files import read_jsonl  # noqa: E402
from elm.common.shard_merge import ShardMergeError  # noqa: E402
from elm.common.shards import shard_dir, take_shard  # noqa: E402
from elm.stages.filter.measure import run as measure  # noqa: E402
from elm.stages.filter.measure.merge import merge_measure  # noqa: E402
from elm.stages.filter.measure.report import summarize_measure  # noqa: E402
from elm.stages.filter.results import BINS_FILE, MC_FILE, NOISE_FILE, OPEN_FILE  # noqa: E402

N, SHARDS, NAME = 7, 3, "2026-10-16_tiny_full"

pytestmark = pytest.mark.skipif(not (prepared_dir() / "papers_9108.csv").exists(),
                                reason="data/prepared is empty: run scripts/prepare/build_questions.py first")


def run(tiny_model, tokenizer, out_dir, **kw):
    args = dict(run_dir=out_dir, limit=N, batch_size=2, mc_batch_size=1, noise_rerun=4, noise_batch_size=1, max_new_tokens=6)
    out = measure.run_measure(tiny_model, tokenizer, "tiny/random", **{**args, **kw})
    summarize_measure(out, verbose=False)
    return out


def without_batch(rows):
    return [{k: v for k, v in r.items() if k != "batch_id"} for r in rows]


def test_three_shards_merged_equal_the_unsharded_run(tiny_model, tokenizer, tmp_dir, serve_team_items):
    papers = load_candidate_papers(N)
    serve_team_items(papers)
    ref = run(tiny_model, tokenizer, tmp_dir / "ref" / NAME)
    out = tmp_dir / NAME
    for k in range(1, SHARDS + 1):
        d = run(tiny_model, tokenizer, shard_dir(out, k, SHARDS), shard=(k, SHARDS))
        card = runs.read_run_card(d)
        assert card["status"] == "complete" and card["shard"] == {"k": k, "n": SHARDS} == card["settings"]["shard"]
        share = take_shard(papers, (k, SHARDS))
        assert [r["paper_id"] for r in read_jsonl(d / OPEN_FILE)] == [p["paper_id"] for p in share]
        assert card["expected"] == {"open": len(share), "noise": [2, 1, 1][k - 1], "mc": {"team": 4 * len(share)}}
    merge_measure(out, SHARDS)
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["shard"] is None and card["settings"]["shard"] is None
    assert card["shards"] == [runs.run_ref(shard_dir(out, k, SHARDS)) for k in range(1, SHARDS + 1)]
    assert card["expected"] == {"open": N, "noise": 4, "mc": {"team": 4 * N}} == runs.read_run_card(ref)["expected"]
    assert card["n_papers"] == N and card["requests"]["ok"] == runs.read_run_card(ref)["requests"]["ok"]
    for name in (OPEN_FILE, NOISE_FILE):                                            # every content column; the batch differs
        merged, expected = read_jsonl(out / name), read_jsonl(ref / name)
        assert without_batch(merged) == without_batch(expected) and len(merged) == (N if name == OPEN_FILE else 4)
        assert [r["batch_id"] for r in merged] != [r["batch_id"] for r in expected] or name == NOISE_FILE
    assert read_jsonl(out / MC_FILE) == read_jsonl(ref / MC_FILE)                    # a letter row names no batch
    assert (out / MC_FILE).read_bytes() == (ref / MC_FILE).read_bytes()
    for name in (BINS_FILE, "README.md"):
        assert (out / name).read_bytes() == (ref / name).read_bytes(), name
    assert all(shard_dir(out, k, SHARDS).is_dir() for k in range(1, SHARDS + 1))     # the shard folders stay
    with pytest.raises(runs.UpstreamError, match="shard 2 of 3 .* merge the shards first"):
        upstream.check_upstream(shard_dir(out, 2, SHARDS), None)
    assert upstream.check_upstream(out, None) == out                                  # the merged run is a normal upstream


def test_a_shard_with_another_setting_or_a_paper_twice_is_refused(tiny_model, tokenizer, tmp_dir, serve_team_items):
    papers = load_candidate_papers(N)
    serve_team_items(papers)
    out = tmp_dir / NAME
    run(tiny_model, tokenizer, shard_dir(out, 1, 2), shard=(1, 2))
    run(tiny_model, tokenizer, shard_dir(out, 2, 2), shard=(2, 2), n_orders=2)        # another setting
    with pytest.raises(ShardMergeError, match="other settings.*\n.*n_orders: shard 1 has 4, shard 2 has 2"):
        merge_measure(out, 2)
    assert not (out / OPEN_FILE).exists()
    with pytest.raises(ShardMergeError, match="shard 1 of 3 is missing"):               # the folders are shards of 2, not of 3
        merge_measure(out, 3)
    assert not (out / OPEN_FILE).exists()
