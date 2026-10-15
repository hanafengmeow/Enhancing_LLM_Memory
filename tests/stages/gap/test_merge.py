"""A gap run on 30 papers in three shards merged back (elm.stages.gap.merge) equals the unsharded run on the tiny
random model: candidate_logp.jsonl byte for byte (a gap row names no batch), bin_table.csv and README.md byte for
byte; and the entry point merges without loading a model."""

import pytest

torch = pytest.importorskip("torch")

import elm.llm.loading  # noqa: E402
from elm.authorship.papers import load_candidate_papers  # noqa: E402
from elm.common import runs  # noqa: E402
from elm.common.config import prepared_dir  # noqa: E402
from elm.common.shards import shard_dir, take_shard  # noqa: E402
from elm.stages.gap import candidates, merge, pipeline  # noqa: E402
from elm.stages.gap.results import BINS_FILE, CANDIDATE_LOGP_FILE  # noqa: E402

from .test_candidates import fake_candidates, own_names, write_filter_run  # noqa: E402

N, SHARDS, NAME = 30, 3, "2026-10-16_tiny_full"

pytestmark = pytest.mark.skipif(not (prepared_dir() / "papers_9108.csv").exists(),
                                reason="data/prepared is empty: run scripts/prepare/build_questions.py first")


def test_three_shards_merged_equal_the_unsharded_run(tiny_model, tokenizer, tmp_dir, monkeypatch):
    papers = load_candidate_papers(N)
    cands, own = fake_candidates(papers), own_names(papers)
    monkeypatch.setattr(merge, "load_candidates", lambda: cands)
    score = lambda folder, part, shard=None: candidates.score_candidates(   # noqa: E731
        tiny_model, tokenizer, folder, part, cands, own, batch_size=8, model_id="tiny", limit=N, filter_run="filter/x",
        card_fields={"upstream_runs": ["filter/x"]}, shard=shard)
    ref = score(tmp_dir / "ref" / NAME, papers)
    out = tmp_dir / NAME
    for k in range(1, SHARDS + 1):
        d = score(shard_dir(out, k, SHARDS), take_shard(papers, (k, SHARDS)), shard=(k, SHARDS))
        card = runs.read_run_card(d)
        assert card["status"] == "complete" and card["shard"] == {"k": k, "n": SHARDS} == card["settings"]["shard"]
        assert card["expected"]["papers"] == len(take_shard(papers, (k, SHARDS)))
    merge.merge_gap(out, SHARDS)
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["shard"] is None and card["settings"]["shard"] is None
    assert card["shards"] == [runs.run_ref(shard_dir(out, k, SHARDS)) for k in range(1, SHARDS + 1)]
    assert card["expected"] == runs.read_run_card(ref)["expected"] and card["n_papers"] == N
    assert card["upstream_runs"] == ["filter/x"] and card["settings"]["filter_run"] == "filter/x"
    for name in (CANDIDATE_LOGP_FILE, BINS_FILE, "README.md"):
        assert (out / name).read_bytes() == (ref / name).read_bytes(), name


def test_the_entry_point_merges_without_a_model(tiny_model, tokenizer, tmp_dir, monkeypatch):
    papers = load_candidate_papers(3)
    cands, own = fake_candidates(papers), own_names(papers)
    monkeypatch.setattr(pipeline, "load_candidates", lambda: cands)
    monkeypatch.setattr(merge, "load_candidates", lambda: cands)
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: (tiny_model, tokenizer))
    done = write_filter_run(tmp_dir / "filter_done", papers, own)
    out = tmp_dir / "gap"
    for k in (1, 2):
        d = pipeline.run_gap(model="qwen3-0.6b", run_dir=str(shard_dir(out, k, 2)), filter_run=str(done), limit=3, shard=(k, 2))
        assert runs.read_run_card(d)["shard"] == {"k": k, "n": 2}
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the merge must not load the model"))
    assert pipeline.run_gap(model="qwen3-0.6b", run_dir=str(out), filter_run=str(done), limit=3, merge_shards=2) == out
    assert runs.read_run_card(out)["status"] == "complete" and len(runs.read_run_card(out)["shards"]) == 2
    with pytest.raises(runs.UpstreamError, match="merge the shards first"):      # a shard is no upstream for the label stage
        from elm.common.upstream import check_upstream
        check_upstream(shard_dir(out, 1, 2), None)
