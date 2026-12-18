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
    """Span alignment requires explicit per-model semi_token_id (never silently assuming 26); rejects future starts."""
    # Empirical per-model semicolon verifier detects non-26 semicolon token ID cleanly
    samples_99 = [
        {"text": "Ann Lee; Bo Park", "finish_reason": "stop", "token_ids": [10, 11, 99, 20, 21]},
        {"text": "Cy Kim; Dee Roe; Eve Fox", "finish_reason": "stop", "token_ids": [5, 99, 6, 99, 7]},
    ]
    res_99 = views.verify_semicolon_token_id(samples_99, model="alt-tok")
    assert res_99["verified"] is True and res_99["semi_token_id"] == 99

    spans_99 = views.extract_candidate_spans(
        text="Ann Lee; Bo Park", finish_reason="stop", kept_names=["Ann Lee", "Bo Park"],
        token_ids=[10, 11, 99, 20, 21], token_logps=[-0.2, -0.4, -0.01, -0.5, -0.1, -0.05],
        semi_token_id=99,
    )
    assert set(spans_99) == {"Ann Lee", "Bo Park"}
    assert spans_99["Ann Lee"]["span_mean"] == pytest.approx(-0.3)

    # Wrong token ID (26 when empirical is 99) fails alignment cleanly -> {}
    spans_wrong = views.extract_candidate_spans(
        text="Ann Lee; Bo Park", finish_reason="stop", kept_names=["Ann Lee", "Bo Park"],
        token_ids=[10, 11, 99, 20, 21], token_logps=[-0.2, -0.4, -0.01, -0.5, -0.1, -0.05],
        semi_token_id=26,
    )
    assert spans_wrong == {}

    # Unverified semi_token_id=None gives clean missingness ({}) without assuming 26
    spans_none = views.extract_candidate_spans(
        text="Ann Lee; Bo Park", finish_reason="stop", kept_names=["Ann Lee", "Bo Park"],
        token_ids=[10, 11, 26, 20, 21], token_logps=[-0.2, -0.4, -0.01, -0.5, -0.1, -0.05],
        semi_token_id=None,
    )
    assert spans_none == {}

    # Ambiguous samples where no token consistently matches ';' count return verified=False, semi_token_id=None
    res_bad = views.verify_semicolon_token_id(
        [
            {"text": "Ann Lee; Bo Park", "finish_reason": "stop", "token_ids": [1, 2, 3]},
            {"text": "Ann Lee; Bo Park", "finish_reason": "stop", "token_ids": [1, 4, 3]},
        ],
        model="broken-tok",
    )
    assert res_bad["verified"] is False and res_bad["semi_token_id"] is None

    opts = [{"option": 1, "text": "Ann Lee", "candidates": 1, "score": 2.0, "l_yes": -0.1, "l_no": -2.1, "label_mass": 0.99}]
    lists_cands = [{"candidate": 8, "option": 1, "names": ["Ann Lee"]}]
    ans = {8: {"candidate": 8, "text": "Ann Lee", "finish_reason": "stop", "forward_sum": -1.0, "forward_mean": -0.5,
               "start": {"rank": 1, "logp": -0.2}, "token_ids": [10], "token_logps": [-0.5, -0.1]}}
    with pytest.raises(ValueError, match="support"):
        views.aggregate_option_signals("p1", opts, lists_cands, ans, k=8, semi_token_id=26)
    with pytest.raises(ValueError, match="future start"):
        views.aggregate_option_signals("p1", opts, lists_cands, ans, k=8, semi_token_id=26, reject_future_in_lists=True)


def test_dry_run_paper_cell_read_only_validation_and_guards(tmp_path):
    """dry_run_paper_cell validates manifest, cards, prompt_sha256, option texts, supports, semi token, zero test rows."""
    cell = views.PAPER_SOURCE_CELLS[("qwen3-32b", 8)]
    src = tmp_path / "data"
    (src / "inputs").mkdir(parents=True)
    # Include a test paper that MUST be skipped cleanly
    p_lines = [
        json.dumps({"paper_id": "p_b1", "block_id": 10, "citation_bin": "129-256", "part": "build",
                    "greedy_text": "Ann Lee; Bo Park", "greedy_finish": "stop", "gold": {"authors": ["Ann Lee", "Bo Park"]}}),
        json.dumps({"paper_id": "p_t1", "block_id": 99, "citation_bin": "0-2", "part": "test",
                    "greedy_text": "Secret Test", "greedy_finish": "stop", "gold": {"authors": ["Secret"]}}),
    ]
    (src / "inputs" / "papers_build_v3.jsonl").write_text("\n".join(p_lines) + "\n", encoding="utf-8")
    manifest = tmp_path / "split.csv"
    manifest.write_text("paper_id,block_id,citation_bin,part\np_b1,10,129-256,build\np_t1,99,0-2,test\n", encoding="utf-8")

    ans_d = src / "runs" / "answer" / f"{cell['answer_tag']}-s1of{cell['answer_shards']}"
    ans_d.mkdir(parents=True)
    (ans_d / "run.json").write_text(json.dumps({"status": "complete", "settings": {"model_revision": cell["model_revision"]}}), encoding="utf-8")
    with gzip.open(ans_d / "candidates.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"paper_id": "p_b1", "candidate": 0, "text": "Ann Lee; Bo Park", "finish_reason": "stop",
                             "forward_sum": -1.0, "forward_mean": -0.2, "start": {"rank": 1, "logp": -0.1},
                             "token_ids": [10, 77, 20], "token_logps": [-0.3, -0.01, -0.4, -0.05]}) + "\n")
    # Create minimal complete cards for remaining answer shards (empty)
    for s in range(2, cell["answer_shards"] + 1):
        sd = src / "runs" / "answer" / f"{cell['answer_tag']}-s{s}of{cell['answer_shards']}"
        sd.mkdir(parents=True)
        (sd / "run.json").write_text(json.dumps({"status": "complete", "settings": {"model_revision": cell["model_revision"]}}), encoding="utf-8")
        with gzip.open(sd / "candidates.jsonl.gz", "wt", encoding="utf-8") as fh:
            pass

    lists_d = src / "runs" / cell["lists_run"]
    lists_d.mkdir(parents=True)
    (lists_d / "run.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    with gzip.open(lists_d / "candidates.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"paper_id": "p_b1", "candidate": 0, "option": 1, "names": ["Ann Lee", "Bo Park"]}) + "\n")

    pool_d = src / "runs" / cell["pool_run"]
    pool_d.mkdir(parents=True)
    (pool_d / "run.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    with gzip.open(pool_d / "options.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"paper_id": "p_b1", "option": 1, "text": "Ann Lee", "candidates": 1}) + "\n")
        fh.write(json.dumps({"paper_id": "p_b1", "option": 2, "text": "Bo Park", "candidates": 1}) + "\n")

    for s in range(1, cell["rec_shards"] + 1):
        rd = src / "runs" / "recognize" / f"{cell['rec_prefix']}-s{s}of{cell['rec_shards']}"
        rd.mkdir(parents=True)
        (rd / "run.json").write_text(json.dumps({
            "status": "complete",
            "settings": {"prompt_sha256": cell["prompt_sha256"], "pool_run": cell["pool_run"],
                         "lists_run": cell["lists_run"], "model_revision": cell["model_revision"]},
        }), encoding="utf-8")
        with gzip.open(rd / "binary.jsonl.gz", "wt", encoding="utf-8") as fh:
            if s == 1:
                fh.write(json.dumps({"paper_id": "p_b1", "candidate_id": 1, "text": "Ann Lee", "score": 2.0, "l_yes": -0.1, "l_no": -2.1, "label_mass": 0.99}) + "\n")
                fh.write(json.dumps({"paper_id": "p_b1", "candidate_id": 2, "text": "Bo Park", "score": 1.5, "l_yes": -0.2, "l_no": -1.7, "label_mass": 0.99}) + "\n")

    rep = views.dry_run_paper_cell(src, manifest, "qwen3-32b", 8, parts=("build",), max_papers=5)
    assert rep["status"] == "PASS"
    assert rep["n_papers_checked"] == 1 and rep["test_rows_skipped"] == 1
    assert rep["semicolon_check"]["semi_token_id"] == 77 and rep["semicolon_check"]["verified"] is True
    assert rep["n_span_aligned"] == 2
    assert "/Users/" not in json.dumps(rep)

    # Refuses corrupted prompt_sha256 on recognize card
    bad_card = src / "runs" / "recognize" / f"{cell['rec_prefix']}-s1of{cell['rec_shards']}" / "run.json"
    bad_card.write_text(json.dumps({
        "status": "complete",
        "settings": {"prompt_sha256": "deadbeef", "pool_run": cell["pool_run"],
                     "lists_run": cell["lists_run"], "model_revision": cell["model_revision"]},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="prompt_sha256"):
        views.dry_run_paper_cell(src, manifest, "qwen3-32b", 8, parts=("build",), max_papers=5)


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
    assert card["feature_manifest"]["n_cols"] == 58 and len(card["feature_manifest"]["ordered_names"]) == 58

    for fn in ("summary.csv", "contrasts.csv", "slice_summary.csv", "weights_summary.csv",
               "feature_manifest.csv", "folds.csv", "per_paper.jsonl.gz", "README.md"):
        assert (run_dir / fn).exists(), fn
    # No extra untracked .json files beside run.json
    assert [p.name for p in run_dir.glob("*.json")] == ["run.json"]

    import csv
    with (run_dir / "summary.csv").open(encoding="utf-8") as fh:
        s_rows = list(csv.DictReader(fh))
    conds = {r["condition"] for r in s_rows}
    # Unconfounded A2/A3 controls
    assert {"A0_ref", "A0_cls_unweighted", "A1_paper_eq", "A2_ridge_cls_w", "A2_cls_weighted", "A3_hard_over_A1"} <= conds
    # True per-model LOMO on BOTH A5 and A6 across all 3 models
    by_cond = {r["condition"]: r for r in s_rows}
    for mode in ("A5", "A6"):
        for tgt in ("qwen3-32b", "qwen2.5-72b", "llama-3.3-70b"):
            cname = f"{mode}_lomo_{tgt}"
            assert cname in by_cond, cname
            assert by_cond[cname]["eval_model"] == tgt
            assert tgt not in by_cond[cname]["train_models"].split(",")

    with (run_dir / "contrasts.csv").open(encoding="utf-8") as fh:
        c_rows = list(csv.DictReader(fh))
    # Direct contrast of A3_hard_over_A1 vs A1_paper_eq exists
    assert any(r["policy"].startswith("A3_hard_over_A1__") and r["baseline"].startswith("A1_paper_eq__") for r in c_rows)
    # LOMO contrasts evaluate against the held-out target model's own rgr_v1
    for tgt in ("qwen3-32b", "qwen2.5-72b", "llama-3.3-70b"):
        assert any(r["policy"].startswith(f"A6_lomo_{tgt}__") and r["eval_model"] == tgt and r["baseline"] == f"rgr_v1__{tgt}" for r in c_rows)

    with (run_dir / "slice_summary.csv").open(encoding="utf-8") as fh:
        sl_names = {r["slice"] for r in csv.DictReader(fh)}
    assert {"all", "high_cit_gt512", "high_cit_gt1024", "bin:0-2", "bin:4097+"} <= sl_names

    first_pp = json.loads(gzip.open(run_dir / "per_paper.jsonl.gz", "rt", encoding="utf-8").readline())
    assert "group" not in first_pp and "model" in first_pp
