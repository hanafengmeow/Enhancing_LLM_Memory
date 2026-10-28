"""The runs a stage reads, and the files of a run that are not in git (shared_core.common.upstream)."""

import pytest

from shared_core.common import runs, upstream  # noqa: E402


def test_check_upstream(tmp, monkeypatch, capsys):
    monkeypatch.setattr(runs, "path", lambda key: tmp)
    run = tmp / "runs" / "filter" / "2026-10-05_qwen3-32b_full"
    run.mkdir(parents=True)
    with pytest.raises(runs.UpstreamError, match="does not exist"):
        upstream.check_upstream("filter/2026-10-05_qwen3-32b_full", "qwen3-32b")     # no run.json yet
    (run / runs.RUN_CARD).write_text('{"model": "qwen/qwen3-32b", "status": "partial", "backend": "openrouter"}')
    with pytest.raises(runs.UpstreamError, match="not complete"):
        upstream.check_upstream("filter/2026-10-05_qwen3-32b_full", "qwen3-32b")
    (run / runs.RUN_CARD).write_text('{"model": "qwen/qwen3-32b", "status": "complete", "backend": "openrouter"}')
    assert upstream.check_upstream("filter/2026-10-05_qwen3-32b_full", "qwen3-32b") == run
    assert "comes from OpenRouter" in capsys.readouterr().out
    with pytest.raises(runs.UpstreamError, match="made with"):
        upstream.check_upstream("filter/2026-10-05_qwen3-32b_full", "qwen3-8b")
    assert upstream.check_upstream("filter/2026-10-05_qwen3-32b_full", "qwen3-0.6b", smoke=True) == run
    assert "smoke test: continuing" in capsys.readouterr().out


def test_check_upstream_refuses_one_shard_of_a_sharded_run(tmp, monkeypatch):
    """A shard run (run.json ``shard: {k, n}``, common/shards.py) is complete but holds a share of the papers: the
    shards are merged first, and the merged run (``shards: [...]``, ``shard: null``) is a normal upstream."""
    monkeypatch.setattr(runs, "path", lambda key: tmp)
    shard = tmp / "runs" / "gap" / "2026-10-16_qwen3-32b_full.shard2of3"
    shard.mkdir(parents=True)
    runs.write_run_card(shard, model="Qwen/Qwen3-32B", status="complete", shard={"k": 2, "n": 3})
    with pytest.raises(runs.UpstreamError, match="shard 2 of 3 of a sharded run: merge the shards first .*--merge-shards 3"):
        upstream.check_upstream(shard, "qwen3-32b")
    merged = tmp / "runs" / "gap" / "2026-10-16_qwen3-32b_full"
    merged.mkdir(parents=True)
    runs.write_run_card(merged, model="Qwen/Qwen3-32B", status="complete", shard=None, shards=[runs.run_ref(shard)])
    assert upstream.check_upstream(merged, "qwen3-32b") == merged


def test_check_upstream_refuses_a_run_whose_big_files_did_not_come_with_it(tmp, monkeypatch):
    monkeypatch.setattr(runs, "path", lambda key: tmp)
    run = tmp / "runs" / "gap" / "2026-10-16_m_cand"
    run.mkdir(parents=True)
    runs.write_run_card(run, model="Qwen/Qwen3-32B", status="complete")
    upstream.write_not_in_git(run, [("candidate_logp.jsonl", 160_000_000)])
    upstream.write_not_in_git(run, [("extra.jsonl", 120_000_000)])          # entries are merged, not replaced
    assert upstream.files_not_in_git(run) == {"candidate_logp.jsonl": "160000000", "extra.jsonl": "120000000"}
    with pytest.raises(runs.UpstreamError, match="not in git.*candidate_logp.jsonl"):
        upstream.check_upstream(run, "qwen3-32b")                            # the laptop after git pull
    for name in ("candidate_logp.jsonl", "extra.jsonl"):
        (run / name).write_text("{}\n", encoding="utf-8")                # copied from the cluster
    assert upstream.check_upstream(run, "qwen3-32b") == run
    assert not list(run.glob(".*.tmp")) and not list(tmp.glob(".*.tmp"))   # atomic writes leave nothing behind


def test_the_split_a_run_was_made_on(tmp_path):
    """The one reader of a run's split.csv sha256 (settings.split_sha256), behind the vectors, steer and evaluate
    stages' refusal of an upstream run made on another split."""
    import json
    assert upstream.split_sha256_of(tmp_path) is None
    (tmp_path / "run.json").write_text(json.dumps({"settings": {"split_sha256": "abc"}}), encoding="utf-8")
    assert upstream.split_sha256_of(tmp_path) == "abc"
