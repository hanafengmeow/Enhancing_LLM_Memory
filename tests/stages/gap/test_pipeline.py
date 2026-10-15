"""Step 1.5 (gap) on the tiny random model: scores, resume, summary, and the script's entry point."""

import json

import pytest

torch = pytest.importorskip("torch")

from elm.common import runs  # noqa: E402
from elm.stages.gap import pipeline  # noqa: E402
from elm.stages.gap.results import RESULT_KEYS, RESULTS_FILE  # noqa: E402
from elm.stages.split.results import split_file  # noqa: E402


def test_score_papers_is_resumable_with_summary(tiny_model, tokenizer, papers, tmp_dir):
    answers = {papers[0]["paper_id"]: "Some Body; Other One"}
    pipeline.score_papers(tiny_model, tokenizer, tmp_dir, papers[:2], answers, batch_size=4, model_id="tiny")
    rows = [json.loads(l) for l in (tmp_dir / RESULTS_FILE).read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["margin"] is not None and rows[1]["margin"] is None
    assert rows[0]["margin"] == pytest.approx(rows[0]["logp_true_total"] - rows[0]["logp_own_total"])
    assert all(tuple(r) == RESULT_KEYS for r in rows)
    pipeline.score_papers(tiny_model, tokenizer, tmp_dir, papers, answers, batch_size=4, model_id="tiny")
    rows = [json.loads(l) for l in (tmp_dir / RESULTS_FILE).read_text().splitlines()]
    assert [r["paper_id"] for r in rows] == [p["paper_id"] for p in papers]            # third paper appended
    assert (tmp_dir / "bin_table.csv").exists() and (tmp_dir / "run.json").exists() and (tmp_dir / "README.md").exists()
    assert "logp_true_total" in (tmp_dir / "README.md").read_text()
    assert runs.read_run_card(tmp_dir)["step"] == "gap"


@pytest.mark.skipif(not split_file("v1").exists(), reason="split v1 is not on this machine")
def test_run_gap_entry_point_on_split_v1(tiny_model, tokenizer, tmp_dir, monkeypatch):
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: (tiny_model, tokenizer))
    # a smoke test (limit) with another model than the split's source run: the check only warns
    out = pipeline.run_gap(model="qwen3-0.6b", run_dir=str(tmp_dir), split_tag="v1", limit=1, splits=["build", "tune"])
    rows = [json.loads(l) for l in (out / RESULTS_FILE).read_text().splitlines()]
    assert len(rows) == 2 and all(tuple(r) == RESULT_KEYS for r in rows)      # one build and one tune paper
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["upstream_runs"] == ["filter/2026-10-05_qwen3-32b_full"]
    assert card["split_name"] == "v1" and card["model"] == "Qwen/Qwen3-0.6B"


@pytest.mark.skipif(not split_file("v1").exists(), reason="split v1 is not on this machine")
def test_run_gap_stops_before_loading_when_an_upstream_run_does_not_fit(monkeypatch):
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the model must not be loaded"))
    with pytest.raises(runs.UpstreamError, match="made with"):
        pipeline.run_gap(model="qwen3-8b", split_tag="v1")                      # a real run, another model
    with pytest.raises(runs.UpstreamError, match="does not exist"):
        pipeline.run_gap(model="qwen3-0.6b", split_tag="v1", limit=1, answers_run="filter/no_such_run")
