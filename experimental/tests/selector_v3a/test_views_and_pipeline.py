"""Stage 3 TDD tests for A4-A6 multi-view source catalog, span extraction, and CPU fixture smoke pipeline."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from experimental.selector_v3a import pipeline, views


def test_nine_cell_source_catalog_and_greedy_origins():
    """All 9 Paper A source cells pin exact runs, prompt hashes, shards, and Greedy origins."""
    assert len(views.PAPER_SOURCE_CELLS) == 9
    expected_keys = {
        (m, k)
        for m in ("qwen3-32b", "qwen2.5-72b", "llama-3.3-70b")
        for k in (8, 16, 32)
    }
    assert set(views.PAPER_SOURCE_CELLS) == expected_keys
    for (m, k), cell in views.PAPER_SOURCE_CELLS.items():
        if m == "qwen3-32b":
            assert cell["greedy_origin"] == "inputs"
        else:
            assert cell["greedy_origin"] == "candidate_0"
        assert cell["prompt_sha256"] == "0a73a1ba2992414d8ba7371f88f64ba639c1f2d0a26b78ded7a931ac229da969"
        assert cell["pool_run"].startswith("people/")
        assert cell["lists_run"].startswith("lists/")


def test_span_extraction_and_future_start_rejection():
    """Span alignment uses token ID 26 with EOS +1; option aggregation rejects future starts >= k."""
    spans = views.extract_candidate_spans(
        text="Ann Lee; Bo Park", finish_reason="stop", kept_names=["Ann Lee", "Bo Park"],
        token_ids=[10, 11, 26, 20, 21], token_logps=[-0.2, -0.4, -0.01, -0.5, -0.1, -0.05],
    )
    assert set(spans) == {"Ann Lee", "Bo Park"}
    assert spans["Ann Lee"]["span_mean"] == pytest.approx(-0.3)

    spans_bad = views.extract_candidate_spans(
        text="Preamble: Ann Lee; Bo Park", finish_reason="stop", kept_names=["Ann Lee", "Bo Park"],
        token_ids=[1, 2, 26, 3], token_logps=[-1.0, -1.0, -0.1, -1.0],
    )
    assert spans_bad == {}

    opts = [{"option": 1, "text": "Ann Lee", "candidates": 1, "score": 2.0, "l_yes": -0.1, "l_no": -2.1, "label_mass": 0.99}]
    # Candidate 8 is a future start when k=8 -> ignored by filter, so support count mismatch raises
    lists_cands = [{"candidate": 8, "option": 1, "names": ["Ann Lee"]}]
    ans = {8: {"candidate": 8, "text": "Ann Lee", "finish_reason": "stop", "forward_sum": -1.0, "forward_mean": -0.5,
               "start": {"rank": 1, "logp": -0.2}, "token_ids": [10], "token_logps": [-0.5, -0.1]}}
    with pytest.raises(ValueError, match="support"):
        views.aggregate_option_signals("p1", opts, lists_cands, ans, k=8)

    # Also refuses explicit future start > k check
    with pytest.raises(ValueError, match="future start"):
        views.aggregate_option_signals("p1", opts, lists_cands, ans, k=8, reject_future_in_lists=True)


def test_a4_a5_a6_view_pooling_and_leave_one_model_out():
    """A4 selects Qwen3 K8/16/32; A5 selects 3 models at K32; A6 selects all 9; LOMO excludes target model."""
    mock_views = [
        {"model": m, "k": k, "paper_id": "p1", "block_id": "b1", "part": "build"}
        for m in ("qwen3-32b", "qwen2.5-72b", "llama-3.3-70b")
        for k in (8, 16, 32)
    ]
    a4 = views.select_pool_views(mock_views, mode="A4_qwen3_k")
    assert len(a4) == 3 and all(v["model"] == "qwen3-32b" for v in a4)

    a5 = views.select_pool_views(mock_views, mode="A5_models_k32")
    assert len(a5) == 3 and all(v["k"] == 32 for v in a5)

    a6 = views.select_pool_views(mock_views, mode="A6_all9")
    assert len(a6) == 9

    a6_lomo = views.select_pool_views(mock_views, mode="A6_all9", holdout_model="qwen2.5-72b")
    assert len(a6_lomo) == 6 and all(v["model"] != "qwen2.5-72b" for v in a6_lomo)


def test_smoke_pipeline_cpu_fixtures_and_real_data_guard(tmp_path, monkeypatch):
    """End-to-end CPU fixture smoke run emits run.json, folds, feature_manifest, weights_summary, verified totals."""
    from shared_core.common import config as core_cfg
    monkeypatch.setenv(core_cfg.DATA_ROOT_ENV, str(tmp_path))
    monkeypatch.setenv(core_cfg.EXPERIMENT_ENV, "experimental")

    cfg_bad = tmp_path / "bad.yaml"
    cfg_bad.write_text(
        "model: qwen3-32b\ntag: bad\nfixture_mode: false\nseed: 42\nfolds: 3\n"
        "n_boot: 20\nci_level: 0.95\nmax_rematch_challengers: 10\nn_fixture_papers: 36\n"
        "tau_controls: [0.0, -0.005]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="fixture_mode"):
        pipeline.run_v3a_fixture_study(cfg_bad)

    cfg = tmp_path / "smoke.yaml"
    cfg.write_text(
        "model: qwen3-32b\ntag: smoke-test\nfixture_mode: true\nseed: 42\nfolds: 3\n"
        "n_boot: 20\nci_level: 0.95\nmax_rematch_challengers: 10\nn_fixture_papers: 36\n"
        "tau_controls: [0.0, -0.005]\n",
        encoding="utf-8",
    )
    run_dir = pipeline.run_v3a_fixture_study(cfg, tag="unit-smoke")
    card_text = (run_dir / "run.json").read_text(encoding="utf-8")
    assert "/Users/" not in card_text and "/home/" not in card_text
    card = json.loads(card_text)
    assert card["status"] == "complete" and card["settings"]["is_smoke"] is True

    for fn in ("summary.csv", "contrasts.csv", "weights_summary.csv", "feature_manifest.json", "folds.json", "per_paper.jsonl.gz", "README.md"):
        assert (run_dir / fn).exists(), fn
    fm = json.loads((run_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    assert fm["n_cols"] == 58 and len(fm["ordered_names"]) == 58
    first_pp = json.loads(gzip.open(run_dir / "per_paper.jsonl.gz", "rt", encoding="utf-8").readline())
    assert "group" not in first_pp
