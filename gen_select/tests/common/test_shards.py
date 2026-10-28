"""shards.py: two shards of a sample run merge into one run holding every paper once, in paper order, with the
shard runs named; a missing shard or a shard run with other settings is refused."""

import json

import pytest

pytest.importorskip("torch")

from gen_select.sample import pipeline  # noqa: E402
from gen_select.sample.results import SAMPLES_FILE  # noqa: E402
from shared_core.authorship.papers import load_papers  # noqa: E402
from shared_core.common.config import path  # noqa: E402
from shared_core.common.files import iter_jsonl_resume  # noqa: E402
from shared_core.common.runs import RunConfigError, UpstreamError, read_run_card  # noqa: E402

EXP = dict(description="test", step="sample", model="qwen3-32b", tag="t", papers="papers_9108.csv", n_samples=2,
           temperature=1.0, top_p=None, top_k=None, seed=42, batch_size=3, max_new_tokens=4)


def _exp(tmp_path, name="e.yaml", **change):
    f = tmp_path / name
    f.write_text(json.dumps({**EXP, **change}), encoding="utf-8")
    return f


def test_two_shards_merge_into_one_run_in_paper_order(tmp_path, tiny_model, tokenizer):
    for k in (1, 2):
        pipeline.run_sample(_exp(tmp_path), tag="sh", model=tiny_model, tokenizer=tokenizer, shard=(k, 2))
    run = pipeline.merge_sample(_exp(tmp_path), 2, tag="sh")
    card = read_run_card(run)
    papers = [p["paper_id"] for p in load_papers(path("data") / "inputs" / "papers_9108.csv")]
    rows = list(iter_jsonl_resume(run / SAMPLES_FILE))
    assert card["status"] == "complete" and card["written"] == {"sample": 6} and len(card["shards"]) == 2
    assert [(r["paper_id"], r["sample_index"]) for r in rows] == [(p, j) for p in papers for j in range(2)]
    assert card["settings"]["shard"] == {"merged_from": 2} and card["settings"]["n_papers"] == 3
    assert "merged from 2 shards" in (run / "README.md").read_text(encoding="utf-8")


def test_a_merge_never_writes_into_an_unsharded_run_of_the_same_tag(tmp_path, tiny_model, tokenizer):
    pipeline.run_sample(_exp(tmp_path), tag="both", model=tiny_model, tokenizer=tokenizer)              # unsharded
    for k in (1, 2):
        pipeline.run_sample(_exp(tmp_path), tag="both", model=tiny_model, tokenizer=tokenizer, shard=(k, 2))
    with pytest.raises(RunConfigError):
        pipeline.merge_sample(_exp(tmp_path), 2, tag="both")


def test_a_missing_shard_or_one_with_other_settings_is_refused(tmp_path, tiny_model, tokenizer):
    pipeline.run_sample(_exp(tmp_path), tag="half", model=tiny_model, tokenizer=tokenizer, shard=(1, 2))
    with pytest.raises(UpstreamError):                                   # shard 2 of 2 was never run
        pipeline.merge_sample(_exp(tmp_path), 2, tag="half")
    pipeline.run_sample(_exp(tmp_path, "hot.yaml", temperature=1.5), tag="half", model=tiny_model, tokenizer=tokenizer,
                        shard=(2, 2))
    with pytest.raises(UpstreamError):                                   # shard 2 drawn at another temperature
        pipeline.merge_sample(_exp(tmp_path), 2, tag="half")


def test_a_merge_never_writes_into_an_unsharded_run_in_progress(tmp_path, tiny_model, tokenizer, monkeypatch):
    real, calls = pipeline.generate_sampled, []

    def stop_after_one_batch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline, "generate_sampled", stop_after_one_batch)
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_sample(_exp(tmp_path), tag="live", model=tiny_model, tokenizer=tokenizer)   # unsharded, started
    monkeypatch.setattr(pipeline, "generate_sampled", real)
    for k in (1, 2):
        pipeline.run_sample(_exp(tmp_path), tag="live", model=tiny_model, tokenizer=tokenizer, shard=(k, 2))
    live = path("data") / "runs" / "sample" / next(d.name for d in (path("data") / "runs" / "sample").iterdir()
                                                   if d.name.endswith("_live"))
    before = (live / SAMPLES_FILE).read_bytes()
    with pytest.raises(RunConfigError):
        pipeline.merge_sample(_exp(tmp_path), 2, tag="live")
    assert (live / SAMPLES_FILE).read_bytes() == before and read_run_card(live)["status"] == "started"
