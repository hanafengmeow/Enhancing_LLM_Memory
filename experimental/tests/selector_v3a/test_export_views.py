"""TDD tests for streaming views_v1 exporter, integrity verifier, V2 overlap check, and V3-B live ingestion."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from experimental.selector_v3a import views
from experimental.selector_v3a.export import exporter, verify


def _build_tiny_source(tmp_path: Path, *, semi_tid: int = 77, k: int = 8, model: str = "qwen2.5-72b"):
    """Create a realistic 2-shard read-only source layout including legacy papers_test_v3.jsonl with new build/test rows."""
    cell = views.PAPER_SOURCE_CELLS[(model, k)]
    src = tmp_path / "src_data"
    (src / "inputs").mkdir(parents=True)

    # New split assigns p_b1 (from papers_build_v3), p_b2 (from legacy papers_test_v3!), p_t1 (from papers_tune_v3),
    # and p_x1 (forbidden new test row sitting in legacy papers_test_v3).
    (src / "inputs" / "papers_build_v3.jsonl").write_text(
        json.dumps({"paper_id": "p_b1", "block_id": 1, "citation_bin": "129-256", "part": "build",
                    "greedy_text": "Ignored Orig", "greedy_finish": "stop", "gold": {"authors": ["Ann Lee", "Bo Park"]}}) + "\n",
        encoding="utf-8",
    )
    (src / "inputs" / "papers_tune_v3.jsonl").write_text(
        json.dumps({"paper_id": "p_t1", "block_id": 2, "citation_bin": "1025-2048", "part": "tune",
                    "greedy_text": "Ignored Tune", "greedy_finish": "stop", "gold": {"authors": ["Cy Kim"]}}) + "\n",
        encoding="utf-8",
    )
    (src / "inputs" / "papers_test_v3.jsonl").write_text(
        "\n".join([
            json.dumps({"paper_id": "p_b2", "block_id": 3, "citation_bin": "0-2", "part": "test",
                        "greedy_text": "Ignored Reassigned", "greedy_finish": "stop", "gold": {"authors": ["Dee Roe"]}}),
            json.dumps({"paper_id": "p_x1", "block_id": 99, "citation_bin": "4097+", "part": "test",
                        "greedy_text": "FORBIDDEN TEST", "greedy_finish": "stop", "gold": {"authors": ["SECRET"]}}),
        ]) + "\n",
        encoding="utf-8",
    )

    manifest = tmp_path / "split.csv"
    manifest.write_text(
        "paper_id,block_id,citation_bin,part\n"
        "p_b1,1,129-256,build\n"
        "p_b2,3,0-2,build\n"
        "p_t1,2,1025-2048,tune\n"
        "p_x1,99,4097+,test\n",
        encoding="utf-8",
    )
    msha = hashlib.sha256(manifest.read_bytes()).hexdigest()

    # Answer shards: split disjointly across shard 1 (p_b1, p_b2) and shard 2 (p_t1)
    for s in range(1, cell["answer_shards"] + 1):
        ad = src / "runs" / "answer" / f"{cell['answer_tag']}-s{s}of{cell['answer_shards']}"
        ad.mkdir(parents=True)
        (ad / "run.json").write_text(json.dumps({"status": "complete", "settings": {"model_revision": cell["model_revision"]}}), encoding="utf-8")
        rows = []
        if s == 1:
            rows = [
                {"paper_id": "p_b1", "candidate": 0, "text": "Ann Lee; Bad Name", "finish_reason": "stop",
                 "forward_sum": -1.2, "forward_mean": -0.3, "start": {"rank": 1, "logp": -0.1},
                 "token_ids": [10, 11, semi_tid, 20, 21], "token_logps": [-0.2, -0.4, -0.01, -0.5, -0.1, -0.05]},
                {"paper_id": "p_b1", "candidate": 1, "text": "Bo Park; Ann Lee", "finish_reason": "stop",
                 "forward_sum": -0.8, "forward_mean": -0.2, "start": {"rank": 2, "logp": -0.3},
                 "token_ids": [30, semi_tid, 10, 11], "token_logps": [-0.15, -0.01, -0.25, -0.2, -0.02]},
                # p_b1 also has a future start candidate=k that MUST be excluded
                {"paper_id": "p_b1", "candidate": k, "text": "Future Author", "finish_reason": "stop",
                 "forward_sum": -0.1, "forward_mean": -0.05, "start": {"rank": 9, "logp": -1.0},
                 "token_ids": [50], "token_logps": [-0.1, -0.01]},
                # p_b2: empty pool case (plus one unkept semicolon answer row for realistic agreement stats)
                {"paper_id": "p_b2", "candidate": 0, "text": "none", "finish_reason": "stop",
                 "forward_sum": -2.0, "forward_mean": -1.0, "start": {"rank": 1, "logp": -0.2},
                 "token_ids": [90], "token_logps": [-1.0, -0.01]},
                {"paper_id": "p_b2", "candidate": 1, "text": "Extra One; Extra Two", "finish_reason": "stop",
                 "forward_sum": -1.1, "forward_mean": -0.3, "start": {"rank": 2, "logp": -0.4},
                 "token_ids": [60, 61, semi_tid, 62, 63], "token_logps": [-0.2, -0.3, -0.01, -0.2, -0.3, -0.01]},
                # p_x1: forbidden test row MUST be skipped
                {"paper_id": "p_x1", "candidate": 0, "text": "SECRET", "finish_reason": "stop",
                 "forward_sum": -0.5, "forward_mean": -0.5, "start": {"rank": 1, "logp": -0.1},
                 "token_ids": [99], "token_logps": [-0.5, -0.01]},
            ]
        elif s == 2:
            rows = [
                # p_t1: missing span on candidate 0 (mismatching token_ids count)
                {"paper_id": "p_t1", "candidate": 0, "text": "Cy Kim; Eve Fox", "finish_reason": "stop",
                 "forward_sum": -1.6, "forward_mean": -0.4, "start": {"rank": 1, "logp": -0.2},
                 "token_ids": [1, 2, 3], "token_logps": [-0.3, -0.4, -0.5, -0.02]},
                {"paper_id": "p_t1", "candidate": 1, "text": "Extra A; Extra B", "finish_reason": "stop",
                 "forward_sum": -1.3, "forward_mean": -0.35, "start": {"rank": 2, "logp": -0.4},
                 "token_ids": [70, semi_tid, 71], "token_logps": [-0.2, -0.01, -0.3, -0.01]},
                {"paper_id": "p_t1", "candidate": 2, "text": "Cy Kim; Dan Wu", "finish_reason": "stop",
                 "forward_sum": -0.9, "forward_mean": -0.22, "start": {"rank": 3, "logp": -0.5},
                 "token_ids": [40, 41, semi_tid, 42], "token_logps": [-0.2, -0.4, -0.01, -0.3, -0.02]},
            ]
        with gzip.open(ad / "candidates.jsonl.gz", "wt", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    ld = src / "runs" / cell["lists_run"]
    ld.mkdir(parents=True)
    (ld / "run.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    with gzip.open(ld / "candidates.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in [
            {"paper_id": "p_b1", "candidate": 0, "option": 1, "names": ["Ann Lee", "Bad Name"]},
            {"paper_id": "p_b1", "candidate": 1, "option": 2, "names": ["Bo Park", "Ann Lee"]},
            {"paper_id": "p_b1", "candidate": k, "option": 99, "names": ["Future Author"]},
            {"paper_id": "p_t1", "candidate": 0, "option": 1, "names": ["Cy Kim", "Eve Fox"]},
            {"paper_id": "p_t1", "candidate": 2, "option": 3, "names": ["Cy Kim", "Dan Wu"]},
        ]:
            fh.write(json.dumps(r) + "\n")

    pd = src / "runs" / cell["pool_run"]
    pd.mkdir(parents=True)
    (pd / "run.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    opts_rows = [
        {"paper_id": "p_b1", "option": 1, "text": "Ann Lee", "candidates": 2},
        {"paper_id": "p_b1", "option": 2, "text": "Bad Name", "candidates": 1},
        {"paper_id": "p_b1", "option": 3, "text": "Bo Park", "candidates": 1},
        {"paper_id": "p_t1", "option": 1, "text": "Cy Kim", "candidates": 2},
        {"paper_id": "p_t1", "option": 2, "text": "Eve Fox", "candidates": 1},
        {"paper_id": "p_t1", "option": 3, "text": "Dan Wu", "candidates": 1},
    ]
    with gzip.open(pd / "options.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in opts_rows:
            fh.write(json.dumps(r) + "\n")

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
                for o in opts_rows:
                    sc = 2.0 if o["text"] in ("Ann Lee", "Bo Park", "Cy Kim") else -1.0
                    fh.write(json.dumps({
                        "paper_id": o["paper_id"], "candidate_id": o["option"], "text": o["text"],
                        "score": sc, "l_yes": -0.1 if sc > 0 else -1.5,
                        "l_no": (-0.1 - sc) if sc > 0 else (-1.5 - sc), "label_mass": 0.99,
                    }) + "\n")
    return src, manifest, msha


def test_export_paper_cell_streaming_atomic_and_label_separated(tmp_path):
    """Exports all 7 artifacts, separates gold, detects non-26 semi token, skips test rows, records span_len."""
    src, manifest, msha = _build_tiny_source(tmp_path, semi_tid=77, k=8, model="qwen2.5-72b")
    out_root = tmp_path / "views_v1"

    rep = exporter.export_paper_cell(
        src, manifest, out_root, "qwen2.5-72b", 8, expected_manifest_sha256=msha, max_challengers=10,
    )
    assert rep["status"] == "COMPLETE"
    assert rep["n_papers"] == 3 and rep["counts_by_part"] == {"build": 2, "tune": 1}
    assert rep["test_rows_skipped"] == 1
    assert rep["semicolon_check"]["semi_token_id"] == 77 and rep["semicolon_check"]["verified"] is True

    cdir = out_root / "qwen2.5-72b_k8"
    for fn in ("items_enriched.jsonl.gz", "gold_and_meta.jsonl.gz", "candidates.jsonl.gz",
               "pairs.jsonl.gz", "manifest.json", "schema.json", "COMPLETE.json"):
        assert (cdir / fn).is_file(), fn

    items = [json.loads(ln) for ln in gzip.open(cdir / "items_enriched.jsonl.gz", "rt", encoding="utf-8")]
    assert [it["paper_id"] for it in items] == ["p_b1", "p_b2", "p_t1"]
    by_pid = {it["paper_id"]: it for it in items}
    for it in items:
        assert "gold" not in it and "citation_bin" not in it and "group" not in it
        assert it["greedy_origin"] == "candidate_0"
    assert by_pid["p_b1"]["greedy_text"] == "Ann Lee; Bad Name"
    assert by_pid["p_b2"]["part"] == "build" and by_pid["p_b2"]["options"] == []
    ann = by_pid["p_b1"]["options"][0]
    assert ann["supporting_starts"] == [0, 1] and ann["support_starts"] == [0, 1]
    assert ann["has_span"] == 1 and ann["span_len"] == pytest.approx(2.0)
    eve = by_pid["p_t1"]["options"][1]
    assert eve["has_span"] == 0 and eve["span_len"] is None and eve["span_logp_mean_max"] == 0.0

    # Verify manifest JSON has zero absolute local paths
    m_txt = (cdir / "manifest.json").read_text(encoding="utf-8")
    assert "/Users/" not in m_txt and "/home/" not in m_txt

    vrep = verify.verify_exported_cell(cdir, manifest, expected_manifest_sha256=msha)
    assert vrep["status"] == "PASS" and vrep["n_papers"] == 3 and vrep["n_test_leaked"] == 0


def test_verify_v2_overlap_exact_match_and_mismatch_rejection(tmp_path):
    """verify_v2_overlap passes at 0.0 max_abs_diff and rejects injected A-score or greedy drift."""
    src, manifest, msha = _build_tiny_source(tmp_path, semi_tid=77, k=8, model="qwen2.5-72b")
    out_root = tmp_path / "views_v1"
    exporter.export_paper_cell(src, manifest, out_root, "qwen2.5-72b", 8, expected_manifest_sha256=msha)
    cdir = out_root / "qwen2.5-72b_k8"

    items = [json.loads(ln) for ln in gzip.open(cdir / "items_enriched.jsonl.gz", "rt", encoding="utf-8")]
    golds = {json.loads(ln)["paper_id"]: json.loads(ln) for ln in gzip.open(cdir / "gold_and_meta.jsonl.gz", "rt", encoding="utf-8")}
    v2_path = tmp_path / "v2_bundle.jsonl.gz"
    with gzip.open(v2_path, "wt", encoding="utf-8") as fh:
        for it in items:
            g = golds[it["paper_id"]]
            fh.write(json.dumps({
                "paper_id": it["paper_id"], "part": it["part"], "citation_bin": g["citation_bin"],
                "block_id": it["block_id"], "greedy_text": it["greedy_text"], "greedy_finish": it["greedy_finish"],
                "gold": g["gold"], "k": it["k"], "options": it["options"],
            }) + "\n")
    ov = verify.verify_v2_overlap(cdir, v2_path)
    assert ov["status"] == "PASS" and ov["n_overlap_papers"] == 3 and ov["max_abs_diff"] == 0.0

    # Inject a small drift on option score -> must raise ValueError
    v2_bad = tmp_path / "v2_bad.jsonl.gz"
    with gzip.open(v2_bad, "wt", encoding="utf-8") as fh:
        for idx, it in enumerate(items):
            g = golds[it["paper_id"]]
            opts = json.loads(json.dumps(it["options"]))
            if idx == 0:
                opts[0]["score"] += 0.01
            fh.write(json.dumps({
                "paper_id": it["paper_id"], "part": it["part"], "citation_bin": g["citation_bin"],
                "block_id": it["block_id"], "greedy_text": it["greedy_text"], "greedy_finish": it["greedy_finish"],
                "gold": g["gold"], "k": it["k"], "options": opts,
            }) + "\n")
    with pytest.raises(ValueError, match="mismatch"):
        verify.verify_v2_overlap(cdir, v2_bad)


def test_exported_items_ingest_live_into_sibling_selector_v3b(tmp_path):
    """Exported items_enriched.jsonl.gz rows pass both selector_v3b adapter and interface/a_records cleanly."""
    v3b_src = Path(__file__).resolve().parents[4] / "selector-v3b" / "experimental" / "src"
    if not v3b_src.is_dir():
        pytest.skip("sibling selector-v3b worktree not present")
    src, manifest, msha = _build_tiny_source(tmp_path, semi_tid=77, k=8, model="qwen2.5-72b")
    out_root = tmp_path / "views_v1"
    exporter.export_paper_cell(src, manifest, out_root, "qwen2.5-72b", 8, expected_manifest_sha256=msha)
    cdir = out_root / "qwen2.5-72b_k8"
    items = [json.loads(ln) for ln in gzip.open(cdir / "items_enriched.jsonl.gz", "rt", encoding="utf-8")]

    core_src = Path(__file__).resolve().parents[3] / "core" / "src"
    probe = (
        "import gzip, json, sys\n"
        "from experimental.selector_v3b import adapter, signals\n"
        "from experimental.selector_v3b.interface import a_records\n"
        "cdir, manifest, msha = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "items = [json.loads(ln) for ln in gzip.open(cdir + '/items_enriched.jsonl.gz', 'rt', encoding='utf-8')]\n"
        "split = adapter.load_split(manifest, msha, {'build': 2, 'tune': 1, 'test': 1})\n"
        "b_items, _, rep = a_records.items_from_a_items(items, split=split)\n"
        "assert rep['n_items'] == 3 and rep['candidates_without_starts'] == 0, rep\n"
        "assert rep['candidates_without_path_signals'] == 0, rep\n"
        "ad_items = []\n"
        "for row in items:\n"
        "    it, out = adapter.item_from_v2_bundle(row, split, task=row['task'], model=row['model'], "
        "model_revision=row['model_revision'], pool_run=row['pool_run'], greedy_origin=row['greedy_origin'], "
        "prompt_hashes=row['prompt_hashes'], source_hashes=row['source_hashes'])\n"
        "    assert out['gold'] == []\n"
        "    ad_items.append(it)\n"
        "pairs_list = [[{'task': it['task'], 'split_version': it['split_version'], 'model': it['model'], "
        "'model_revision': it['model_revision'], 'k': it['k'], 'item_id': it['item_id'], 'incumbent_slot': 1, 'candidate_id': 3}] "
        "if it['item_id'] == 'p_b1' else [] for it in ad_items]\n"
        "X, names, _, used = signals.pair_matrix(ad_items, pairs_list, {'prefix_shares': [0.25, 0.5]})\n"
        "assert X.shape == (1, len(names)) and used == [1]\n"
        "idx_st = names.index('old_first_start_frac')\n"
        "assert not (X[0, idx_st] != X[0, idx_st])\n"
        "assert items[0]['options'][0]['span_len'] == 2.0\n"
        "print('OK')\n"
    )
    env = {"PYTHONPATH": f"{v3b_src}:{core_src}", "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, "-c", probe, str(cdir), str(manifest), msha], capture_output=True, text=True, env=env)
    assert done.returncode == 0, f"stdout={done.stdout}\nstderr={done.stderr}"
    assert done.stdout.strip() == "OK"
