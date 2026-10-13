"""Collecting the diffs of one contrast method for many papers (elm.stages.vectors.diffs)."""

import pytest

torch = pytest.importorskip("torch")

from elm.stages.vectors import diffs  # noqa: E402
from elm.stages.vectors.methods.aggregation import aggregate  # noqa: E402

N_LAYERS, HIDDEN = 3, 32


def test_collect_diffs_is_resumable(tiny_model, tokenizer, papers, tmp_dir):
    data = diffs.collect_diffs(tiny_model, tokenizer, papers[:2], "one_swap", tmp_dir)
    assert data["diffs"].shape == (2, N_LAYERS, HIDDEN) and data["diffs"].dtype == torch.float16
    data = diffs.collect_diffs(tiny_model, tokenizer, papers, "one_swap", tmp_dir)    # one more paper
    assert data["paper_ids"] == [p["paper_id"] for p in papers] and data["diffs"].shape[0] == 3
    loaded = diffs.load_diffs(diffs.diffs_file(tmp_dir, "one_swap"))
    assert torch.equal(loaded["diffs"], data["diffs"]) and loaded["position"].startswith("last token")
    aggs = aggregate(data["diffs"])
    assert aggs["mean"].shape == (N_LAYERS, HIDDEN)


def test_papers_without_a_diff_are_listed_as_skipped(tiny_model, tokenizer, papers, tmp_dir):
    data = diffs.collect_diffs(tiny_model, tokenizer, papers[:2], "open_names", tmp_dir, answers={})
    assert data["paper_ids"] == [] and data["skipped"] == [p["paper_id"] for p in papers[:2]]
    assert data["position"] == "first token of each name in the replayed answer"
