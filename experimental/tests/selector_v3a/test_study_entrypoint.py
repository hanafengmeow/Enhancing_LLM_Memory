"""TDD tests for unified CPU Paper study entrypoint, full-K LOMO, equal-budget rule, and frozen judge."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experimental.selector_v3a import evaluation, pipeline, proposals
from experimental.selector_v3a.study import judge as jmod, runner


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_cell_meta(cdir: Path, m: str, k: int, n_papers: int, counts: dict, split_ver: str = "citation_502030_v1") -> None:
    files = {
        fn: {"sha256": _sha256_file(cdir / fn), "bytes": (cdir / fn).stat().st_size}
        for fn in ("items_enriched.jsonl.gz", "gold_and_meta.jsonl.gz")
    }
    meta = {
        "status": "COMPLETE", "model": m, "k": int(k), "split_version": split_ver,
        "split_manifest_sha256": "a" * 64, "n_papers": n_papers, "counts_by_part": counts, "files": files,
    }
    (cdir / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    (cdir / "COMPLETE.json").write_text(json.dumps(meta), encoding="utf-8")


def _write_synthetic_views_v1(views_root: Path, n_papers: int = 36, seed: int = 42) -> None:
    all_rows = pipeline._make_synthetic_views(n_papers, seed=seed)
    by_cell: dict[tuple[str, int], list[dict]] = {}
    for r in all_rows:
        by_cell.setdefault((r["model"], int(r["k"])), []).append(r)
    for (m, k), rows in by_cell.items():
        cdir = views_root / f"{m}_k{k}"
        cdir.mkdir(parents=True, exist_ok=True)
        counts = {"build": 0, "tune": 0}
        with gzip.open(cdir / "items_enriched.jsonl.gz", "wt", encoding="utf-8") as fi, \
             gzip.open(cdir / "gold_and_meta.jsonl.gz", "wt", encoding="utf-8") as fg:
            for r in rows:
                counts[r["part"]] += 1
                fi.write(json.dumps({
                    "paper_id": r["paper_id"], "block_id": r["block_id"], "part": r["part"],
                    "model": m, "k": k, "greedy_text": r["greedy_text"], "greedy_finish": r["greedy_finish"],
                    "options": r["options"],
                }) + "\n")
                fg.write(json.dumps({
                    "paper_id": r["paper_id"], "block_id": r["block_id"], "part": r["part"],
                    "model": m, "k": k, "citation_bin": r["citation_bin"], "gold": r["gold"],
                }) + "\n")
        _write_cell_meta(cdir, m, k, len(rows), counts)


def test_real_fit_lock_refuses_unlock_bypass(tmp_path, monkeypatch):
    """study_v3a_paper.yaml refuses real-data fitting when allow_real_fit is False."""
    from shared_core.common import config as core_cfg
    monkeypatch.setenv(core_cfg.DATA_ROOT_ENV, str(tmp_path / "dr"))
    monkeypatch.setenv(core_cfg.EXPERIMENT_ENV, "experimental")
    cfg_path = Path(__file__).resolve().parents[2] / "config" / "selector_v3a" / "study_v3a_paper.yaml"
    with pytest.raises(ValueError, match="locked"):
        runner.run_paper_study(cfg_path, views_root=tmp_path, allow_real_fit=False)
    with pytest.raises(ValueError, match="locked"):
        runner.run_paper_study(cfg_path, views_root=tmp_path, allow_real_fit=True)
    # fixture_mode=true refuses pointing at real views_v1 directory
    fx_cfg = Path(__file__).resolve().parents[2] / "config" / "selector_v3a" / "study_v3a_fixture_entry.yaml"
    assert "selector-v3a" in str(runner.REAL_VIEWS_V1) and "experimental/data/inputs/selector_v3a/views_v1" in str(runner.REAL_VIEWS_V1)
    with pytest.raises(ValueError, match="refuses real"):
        runner.run_paper_study(fx_cfg, views_root=runner.REAL_VIEWS_V1)
    # Standalone fixture_mode=true with views_root=None uses in-memory synthetic views (never reads disk)
    monkeypatch.setattr(runner, "ALL_MODELS", ("qwen3-32b", "qwen2.5-72b", "llama-3.3-70b"))
    run_s = runner.run_paper_study(fx_cfg, views_root=None, tag="standalone-check")
    assert (run_s / "run.json").is_file()


def test_equal_budget_rule_respects_budget_and_conflicts():
    """apply_equal_budget_rule accepts at most target_n_edits non-conflicting rem_unlocked swaps."""
    opts = [
        {"option": 1, "text": "Bad0", "candidates": 1, "score": -2.0, "l_yes": -2.1, "l_no": -0.1, "label_mass": 0.99},
        {"option": 2, "text": "Bad1", "candidates": 1, "score": -1.5, "l_yes": -1.6, "l_no": -0.1, "label_mass": 0.99},
        {"option": 3, "text": "Good0", "candidates": 3, "score": 3.0, "l_yes": -0.05, "l_no": -3.05, "label_mass": 0.99},
        {"option": 4, "text": "Good1", "candidates": 2, "score": 1.0, "l_yes": -0.2, "l_no": -1.2, "label_mass": 0.99},
    ]
    recs = [
        proposals.build_paper_record("p1", "Bad0; Bad1", "stop", opts, 8),
        proposals.build_paper_record("p2", "Bad0; Bad1", "stop", opts, 8),
    ]
    out0 = proposals.apply_equal_budget_rule(recs, 0)
    assert sum(o["n_accepted"] for o in out0) == 0
    out2 = proposals.apply_equal_budget_rule(recs, 2)
    assert sum(o["n_accepted"] for o in out2) == 2
    out10 = proposals.apply_equal_budget_rule(recs, 10)
    assert sum(o["n_accepted"] for o in out10) == 4


def test_study_entrypoint_joint_9_full_k_lomo_and_frozen_judge_roundtrip(tmp_path, monkeypatch):
    """End-to-end synthetic views_v1 run verifies protocols (1), (2), (3), equal-budget, and zero extra JSON."""
    from shared_core.common import config as core_cfg
    monkeypatch.setenv(core_cfg.DATA_ROOT_ENV, str(tmp_path / "data_root"))
    monkeypatch.setenv(core_cfg.EXPERIMENT_ENV, "experimental")

    vroot = tmp_path / "views_v1"
    _write_synthetic_views_v1(vroot, n_papers=36, seed=42)
    cfg = tmp_path / "entry.yaml"
    cfg.write_text(
        "model: paper-all9\ntag: test-entry\nfixture_mode: true\nallow_real_fit: false\n"
        "split_version: citation_502030_v1\nfeature_set: freq_a_path_span\nseed: 42\n"
        "folds: 3\nn_boot: 20\nci_level: 0.95\nmax_rematch_challengers: 10\n"
        "tau_grid: [-0.005, 0.0, 0.005]\nestimator: ridge\nobjective: delta_recall\n"
        "ridge_alpha_mode: block_cv\nfixed_alpha: 10.0\nalpha_grid: [1.0, 10.0, 100.0]\n"
        "views_subdir: experimental/data/inputs/selector_v3a/views_v1\n",
        encoding="utf-8",
    )
    run_dir = runner.run_paper_study(cfg, views_root=vroot, tag="unit-entry")
    assert [p.name for p in run_dir.glob("*.json")] == ["run.json"]
    card_txt = (run_dir / "run.json").read_text(encoding="utf-8")
    assert "/Users/" not in card_txt and "/home/" not in card_txt
    card = json.loads(card_txt)
    assert card["status"] == "complete" and card["headline"]["joint_views_evaluated"] == 9
    assert card["written"]["n_judges"] == 4  # 1 joint + 3 A6 LOMO judges

    with (run_dir / "summary.csv").open(encoding="utf-8") as fh:
        s_rows = list(csv.DictReader(fh))
    # Protocol (1): A6_joint_all9 evaluated on ALL 9 (model, k) tune views (not K32 only!)
    joint_evals = {(r["eval_model"], int(r["eval_k"])) for r in s_rows if r["condition"] == "A6_joint_all9"}
    expected_9 = {(m, k) for m in runner.ALL_MODELS for k in (8, 16, 32)}
    assert joint_evals == expected_9
    # Equal budget rule evaluated on ALL 9 views and never exceeds A6 edit budget
    s_by_cond_mk = {(r["condition"], r["eval_model"], int(r["eval_k"])): r for r in s_rows}
    for m, k in expected_9:
        assert int(s_by_cond_mk[("equal_budget_rule", m, k)]["n_edits"]) <= int(s_by_cond_mk[("A6_joint_all9", m, k)]["n_edits"])

    # Protocol (2): Full-K model LOMO excludes target from ALL K in train, evaluates ALL 3 K per target
    for pfx in ("A5", "A6"):
        for tgt in runner.ALL_MODELS:
            cname = f"{pfx}_lomo_{tgt}"
            evs = [r for r in s_rows if r["condition"] == cname]
            assert {int(r["eval_k"]) for r in evs} == {8, 16, 32}
            for r in evs:
                assert r["eval_model"] == tgt and tgt not in r["train_models"].split(",")

    with (run_dir / "contrasts.csv").open(encoding="utf-8") as fh:
        c_rows = list(csv.DictReader(fh))
    for tgt in runner.ALL_MODELS:
        for k in (8, 16, 32):
            assert any(r["policy"] == f"A6_lomo_{tgt}__{tgt}_k{k}" and r["baseline"] == f"rgr_v1__{tgt}_k{k}" for r in c_rows)

    # Exact parity between summary.csv and per_paper.jsonl.gz
    pp_by_pol: dict[tuple, list[dict]] = {}
    with gzip.open(run_dir / "per_paper.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            pp_by_pol.setdefault((r["condition"], r["model"], int(r["k"]), r["policy"]), []).append(r)
    for r in s_rows:
        pprows = pp_by_pol[(r["condition"], r["eval_model"], int(r["eval_k"]), r["policy"])]
        assert len(pprows) == int(r["n_papers"])
        assert sum(int(x["m"]) for x in pprows) == int(r["m"])
        assert sum(int(x["h"]) for x in pprows) == int(r["h"])
        assert sum(int(x["net_m"]) for x in pprows) == int(r["net_m"])

    # Protocol (3): Serializable frozen judge round-trip on mock cross-task (PopQA-like) view
    from sklearn.linear_model import Ridge, RidgeCV
    j_path = run_dir / "a6_joint_all9_judge.pt"
    assert j_path.is_file()
    loaded = jmod.load_frozen_judge(j_path)
    assert isinstance(loaded["model"].named_steps["reg"], Ridge)
    assert not isinstance(loaded["model"].named_steps["reg"], RidgeCV)
    assert loaded["alpha_cv_mode"] == "author_block_grouped_in_fold_scaled"
    with (run_dir / "judge_manifest.csv").open(encoding="utf-8") as fh:
        jm_rows = list(csv.DictReader(fh))
    assert all(r["alpha_cv_mode"] == "author_block_grouped_in_fold_scaled" and float(r["selected_alpha"]) > 0 for r in jm_rows)
    cross_rows = [r for r in pipeline._make_synthetic_views(6, seed=99) if r["model"] == "qwen3-32b" and r["k"] == 8]
    outs1, u1 = jmod.score_view_with_judge(loaded, cross_rows)
    outs2, u2 = jmod.score_view_with_judge(loaded, cross_rows)
    assert np.array_equal(u1, u2) and outs1 == outs2
    bad_j = {**loaded, "schema_hash": "deadbeef"}
    with pytest.raises(ValueError, match="schema mismatch"):
        jmod.score_view_with_judge(bad_j, cross_rows)


def test_load_exported_views_strict_guards(tmp_path):
    """Strict loader checks zip line parity, file SHA-256, model/K, unique IDs, split/block isolation, and cross-cell set."""
    def _mk(sub: str, mut=None):
        vr = tmp_path / sub
        _write_synthetic_views_v1(vr, n_papers=12, seed=42)
        if mut:
            mut(vr)
        return vr

    def _rw_cell(cdir: Path, items: list[dict], golds: list[dict], *, m: str = "qwen3-32b", k: int = 8, refresh: bool = True):
        with gzip.open(cdir / "items_enriched.jsonl.gz", "wt", encoding="utf-8") as fi:
            for x in items: fi.write(json.dumps(x) + "\n")
        with gzip.open(cdir / "gold_and_meta.jsonl.gz", "wt", encoding="utf-8") as fg:
            for x in golds: fg.write(json.dumps(x) + "\n")
        if refresh:
            cnt = {"build": sum(1 for x in items if x["part"] == "build"), "tune": sum(1 for x in items if x["part"] == "tune")}
            _write_cell_meta(cdir, m, k, len(items), cnt)

    def _read_cell(cdir: Path):
        it = [json.loads(ln) for ln in gzip.open(cdir / "items_enriched.jsonl.gz", "rt", encoding="utf-8")]
        gm = [json.loads(ln) for ln in gzip.open(cdir / "gold_and_meta.jsonl.gz", "rt", encoding="utf-8")]
        return it, gm

    # 1. Valid 2-cell load passes
    vr_ok = _mk("ok")
    loaded = runner.load_exported_views(vr_ok, cells=(("qwen3-32b", 8), ("qwen3-32b", 16)), expected_split_version="citation_502030_v1")
    assert len(loaded[("qwen3-32b", 8)]) == 12 and len(loaded[("qwen3-32b", 16)]) == 12

    # 2. Truncated gold_and_meta caught even with refreshed SHA-256 (zip strict=True)
    def _trunc(vr):
        cd = vr / "qwen3-32b_k8"; it, gm = _read_cell(cd); _rw_cell(cd, it, gm[:-1])
    with pytest.raises(ValueError, match="line count|argument 2 is shorter"):
        runner.load_exported_views(_mk("trunc", _trunc), cells=(("qwen3-32b", 8),))

    # 3. Corrupted file SHA-256 vs manifest.json / COMPLETE.json
    def _bad_sha(vr):
        cd = vr / "qwen3-32b_k8"; it, gm = _read_cell(cd); _rw_cell(cd, it, gm[:-1], refresh=False)
    with pytest.raises(ValueError, match="sha256"):
        runner.load_exported_views(_mk("badsha", _bad_sha), cells=(("qwen3-32b", 8),))

    # 4. Wrong model / k inside metadata or JSONL row
    def _bad_meta_k(vr):
        cd = vr / "qwen3-32b_k8"; m = json.loads((cd / "manifest.json").read_text()); m["k"] = 16
        (cd / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="model|k "):
        runner.load_exported_views(_mk("badmk", _bad_meta_k), cells=(("qwen3-32b", 8),))

    def _bad_row_model(vr):
        cd = vr / "qwen3-32b_k8"; it, gm = _read_cell(cd); it[0]["model"] = "llama-3.3-70b"; _rw_cell(cd, it, gm)
    with pytest.raises(ValueError, match="model"):
        runner.load_exported_views(_mk("badrm", _bad_row_model), cells=(("qwen3-32b", 8),))

    # 5. Duplicate paper_id inside a cell
    def _dup(vr):
        cd = vr / "qwen3-32b_k8"; it, gm = _read_cell(cd); it[1]["paper_id"] = it[0]["paper_id"]; gm[1]["paper_id"] = gm[0]["paper_id"]
        _rw_cell(cd, it, gm)
    with pytest.raises(ValueError, match="duplicate"):
        runner.load_exported_views(_mk("dup", _dup), cells=(("qwen3-32b", 8),))

    # 6. Forbidden test row and build/tune block overlap
    def _test_row(vr):
        cd = vr / "qwen3-32b_k8"; it, gm = _read_cell(cd); it[0]["part"] = "test"; gm[0]["part"] = "test"
        _rw_cell(cd, it, gm)
    with pytest.raises(ValueError, match="test"):
        runner.load_exported_views(_mk("testrow", _test_row), cells=(("qwen3-32b", 8),))

    def _blk_overlap(vr):
        cd = vr / "qwen3-32b_k8"; it, gm = _read_cell(cd)
        t_idx = next(i for i, x in enumerate(it) if x["part"] == "tune")
        b_blk = next(x["block_id"] for x in it if x["part"] == "build")
        it[t_idx]["block_id"] = b_blk; gm[t_idx]["block_id"] = b_blk; _rw_cell(cd, it, gm)
    with pytest.raises(ValueError, match="overlap"):
        runner.load_exported_views(_mk("blkov", _blk_overlap), cells=(("qwen3-32b", 8),))

    # 7. Cross-cell paper set mismatch
    def _xcell(vr):
        cd = vr / "qwen3-32b_k16"; it, gm = _read_cell(cd); _rw_cell(cd, it[:-1], gm[:-1], k=16)
    with pytest.raises(ValueError, match="cross-cell"):
        runner.load_exported_views(_mk("xcell", _xcell), cells=(("qwen3-32b", 8), ("qwen3-32b", 16)))
