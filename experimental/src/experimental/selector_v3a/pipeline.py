"""CPU fixture smoke pipeline for Selector V3-A (A0-A6, rule controls, tau=0 vs -0.005)."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import yaml

from shared_core.common.config import ConfigError, check_keys, use_experiment
from shared_core.common.files import write_text_atomic
from shared_core.common.runs import COMPLETE, STARTED, check_settings, experiment_entry, new_run_dir, write_run_card

from . import SCHEMA_VERSION, evaluation, features, objectives, proposals, views, weights

EXPERIMENT, STUDY = "experimental", "selector_v3a"
CONFIG_KEYS = (
    "model", "tag", "fixture_mode", "seed", "folds", "n_boot",
    "ci_level", "max_rematch_challengers", "n_fixture_papers", "tau_controls",
)
FOLDER = Path(__file__).resolve().parents[3]


def _load_cfg(exp_path: str | Path) -> dict:
    p = Path(exp_path)
    file = p.resolve() if p.is_file() else FOLDER / "config" / p
    if not file.is_file():
        raise ConfigError(f"no experiment config {exp_path}")
    cfg = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(cfg, CONFIG_KEYS, file.name)
    missing = [k for k in CONFIG_KEYS if k not in cfg]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing}")
    return {**cfg, "file": file}


def _make_synthetic_views(n_papers: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    n_build = int(round(0.67 * n_papers))
    for i in range(n_papers):
        part = "build" if i < n_build else "tune"
        pid, blk = f"syn_p{i:03d}", f"syn_b{i // 2:03d}"
        c_bin = "1025-2048" if i % 4 == 0 else "17-32"
        gold = [f"AuthA_{i}", f"AuthB_{i}"]
        g0 = f"AuthA_{i}" if i % 3 == 0 else f"Wrong0_{i}"
        g1 = f"Wrong1_{i}"
        for m in ("qwen3-32b", "qwen2.5-72b", "llama-3.3-70b"):
            for k in (8, 16, 32):
                opts = []
                for oid, txt, is_true in ((1, g0, g0 == gold[0]), (2, g1, False), (3, gold[1], True),
                                          (4, f"Noise_{i}", False), (5, f"Alt_{i}", i % 5 == 0)):
                    c = int(np.clip(rng.integers(2 if is_true else 1, min(k, 8) + 1), 1, k))
                    sc = float((2.5 if is_true else -1.0) + rng.normal(0.0, 0.8))
                    fp = float(np.clip(0.45 if is_true else 0.12 + rng.normal(0.0, 0.05), 0.01, 0.99))
                    fm = float((-0.3 if is_true else -1.1) + rng.normal(0.0, 0.2))
                    opts.append({
                        "option": oid, "text": txt, "candidates": c, "score": sc,
                        "l_yes": -0.05 if sc > 0 else -1.5, "l_no": -0.05 - sc if sc > 0 else -1.5 - sc,
                        "label_mass": 0.99, "has_path": 1, "path_prob_sum": fp, "path_mean_prob_sum": fp,
                        "path_fmean_max": fm, "path_fmean_mean": fm - 0.05, "path_fsum_max": fm * 4.0,
                        "start_rank_min": float(1 if is_true else 3), "start_rank_mean": float(2 if is_true else 4),
                        "start_logp_max": fm, "first_pos_frac": 0.7 if is_true else 0.1,
                        "rel_pos_mean": 0.1 if is_true else 0.5, "cand0_present": int(oid in (1, 2)),
                        "has_span": 1, "span_cov_frac": 1.0, "span_logp_mean_max": fm,
                        "span_logp_mean_avg": fm, "span_logp_min_max": fm - 0.4,
                        "span_first_tok_logp_max": fm - 0.1, "span_minus_path_fmean": 0.0,
                    })
                rows.append({
                    "paper_id": pid, "block_id": blk, "part": part, "citation_bin": c_bin,
                    "model": m, "k": k, "greedy_text": f"{g0}; {g1}", "greedy_finish": "stop",
                    "gold": {"authors": gold}, "options": opts,
                })
    return rows


def _pack(vrows: list[dict], max_rem: int) -> dict:
    recs = [proposals.build_paper_record(r["paper_id"], r["greedy_text"], r["greedy_finish"], r["options"], r["k"]) for r in vrows]
    ps = [proposals.build_expanded_pairs(rec, max_challengers=max_rem, strict_freq=False) for rec in recs]
    X, names = features.pair_feature_matrix(recs, ps, feature_set="freq_a_path_span")
    y_m, y_rec, y_cls, pids, mods, ks, blks = [], [], [], [], [], [], []
    for r, rec, plist in zip(vrows, recs, ps):
        for lab in proposals.label_pair_outcomes(rec, plist, r["gold"]["authors"]):
            y_m.append(lab["delta_m"]); y_rec.append(lab["delta_recall"]); y_cls.append(lab["y_cls"])
            pids.append(r["paper_id"]); mods.append(r["model"]); ks.append(int(r["k"])); blks.append(r["block_id"])
    return {
        "rows": vrows, "records": recs, "pairs": ps, "X": X, "names": names,
        "y_m": np.asarray(y_m, dtype=np.float64), "y_rec": np.asarray(y_rec, dtype=np.float64),
        "y_cls": np.asarray(y_cls, dtype=int), "pids": pids, "models": mods, "ks": ks, "blocks": blks,
    }


def _write_csv(file: Path, rows: list[dict]) -> None:
    if not rows:
        write_text_atomic(file, "")
        return
    with file.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def run_v3a_fixture_study(exp_path: str | Path, tag: str | None = None) -> Path:
    """Execute A0-A6 smoke pipeline on deterministic CPU synthetic fixtures (never real data)."""
    use_experiment(EXPERIMENT)
    cfg = _load_cfg(exp_path)
    if not bool(cfg["fixture_mode"]):
        raise ValueError("Phase boundary guard: fixture_mode must be true (no real-data fitting in V3-A scaffold)")
    seed, n_folds = int(cfg["seed"]), int(cfg["folds"])
    n_boot, ci = int(cfg["n_boot"]), float(cfg["ci_level"])
    max_rem = int(cfg["max_rematch_challengers"])
    tau_controls = [float(t) for t in cfg["tau_controls"]]

    settings = {k: v for k, v in cfg.items() if k != "file"}
    settings["schema_version"] = SCHEMA_VERSION
    settings["is_smoke"] = True
    run_dir = new_run_dir(STUDY, cfg["model"], tag or cfg["tag"])
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(cfg["file"]), inputs=[], upstream_runs=[])

    all_views = _make_synthetic_views(int(cfg["n_fixture_papers"]), seed=seed)
    tr_k32 = [r for r in all_views if r["part"] == "build" and r["model"] == "qwen3-32b" and r["k"] == 32]
    va_k32 = [r for r in all_views if r["part"] == "tune" and r["model"] == "qwen3-32b" and r["k"] == 32]
    pk_tr, pk_va = _pack(tr_k32, max_rem), _pack(va_k32, max_rem)
    weights.assert_disjoint_blocks(pk_tr["blocks"], pk_va["blocks"])

    fm = features.audit_feature_matrix(pk_tr["X"], pk_tr["names"], requested=features.V2_58_FEATURES)
    folds_tr = weights.assign_block_folds(pk_tr["blocks"], n_folds=n_folds, seed=seed)

    summary_rows, w_rows, pp_all, scored_map = [], [], [], {}
    def _record(cond: str, policy: str, tau: float | None, outs: list[dict]) -> None:
        sc = evaluation.score_policy_outputs(pk_va["rows"], outs)
        evaluation.verify_per_paper_totals(sc["summary"], sc["per_paper"])
        scored_map[policy] = sc
        summary_rows.append({"condition": cond, "policy": policy, "tau": tau, **sc["summary"]})
        pp_all.extend({**r, "condition": cond, "policy": policy} for r in sc["per_paper"])

    # Rule controls including identical-proposal rem_unlocked rule
    _record("rule", "greedy", None, [proposals.apply_keep_replace(r, p, mode="greedy") for r, p in zip(pk_va["records"], pk_va["pairs"])])
    _record("rule", "rgr_v1", None, [proposals.apply_keep_replace(r, proposals.strict_zip_pairs(r), mode="rgr_v1") for r in pk_va["records"]])
    _record("rule", "rgr_v1_rematch", None, [proposals.apply_rgr_rematch(r, max_rem) for r in pk_va["records"]])
    _record("rule", "rgr_unlocked_rule", None, [proposals.apply_rgr_unlocked_rule(r, max_rem) for r in pk_va["records"]])

    # A0-A3 on Qwen3-32B K32 build
    w_a1 = weights.paper_equal_weights(pk_tr["pids"])
    w_a2 = weights.class_weights(pk_tr["y_cls"], zero_floor=0.25)
    oof_a0 = objectives.cross_fit_objective(pk_tr["X"], pk_tr["y_m"], pk_tr["y_rec"], pk_tr["y_cls"], pk_tr["names"], folds_tr, "delta_recall", "ridge", seed=seed)
    w_a3 = weights.mine_hard_weights(oof_a0, pk_tr["y_rec"], base_weights=w_a1, top_frac=0.25, boost=2.0)

    for cond, w_vec, obj, est in (
        ("A0_ref", None, "delta_recall", "ridge"),
        ("A1_paper_eq", w_a1, "delta_recall", "ridge"),
        ("A2_cls_keep0", w_a2, "gain_loss_cls", "logistic"),
        ("A3_hard_oof", w_a3, "delta_recall", "ridge"),
        ("A0_obj_delta_m", None, "delta_m", "ridge"),
    ):
        fitted = objectives.fit_objective(pk_tr["X"], pk_tr["y_m"], pk_tr["y_rec"], pk_tr["y_cls"], pk_tr["names"], obj, est, sample_weight=w_vec, seed=seed)
        u_va = objectives.predict_objective_utility(fitted, pk_va["X"], pk_va["names"])
        w_rows.append({"condition": cond, "raw_rows": len(pk_tr["pids"]), "unique_papers": len(set(pk_tr["pids"])), "kish_n_eff": fitted["kish_n_eff"]})
        for tau in tau_controls:
            _record(cond, f"{cond}__{obj}_{est}__tau{tau}", tau, objectives.apply_bipartite_outputs(pk_va["records"], pk_va["pairs"], u_va, tau))

    # A4-A6 multi-view pooling (with LOMO holdout on A5/A6 check)
    for mode, holdout in (("A4_qwen3_k", None), ("A5_models_k32", None), ("A6_all9", None), ("A6_all9", "qwen2.5-72b")):
        sel = [r for r in views.select_pool_views([x for x in all_views if x["part"] == "build"], mode, holdout_model=holdout)]
        pk_p = _pack(sel, max_rem)
        wp, ws = weights.pooled_view_weights(pk_p["pids"], pk_p["models"], pk_p["ks"], mode="paper_equal")
        tag_c = mode if holdout is None else f"{mode}_lomo_no_{holdout}"
        fitted = objectives.fit_objective(pk_p["X"], pk_p["y_m"], pk_p["y_rec"], pk_p["y_cls"], pk_p["names"], "delta_recall", "ridge", sample_weight=wp, seed=seed)
        u_va = objectives.predict_objective_utility(fitted, pk_va["X"], pk_va["names"])
        w_rows.append({"condition": tag_c, "raw_rows": ws["raw_rows"], "unique_papers": ws["unique_papers"], "kish_n_eff": ws["kish_n_eff"]})
        _record(tag_c, f"{tag_c}__tau0.0", 0.0, objectives.apply_bipartite_outputs(pk_va["records"], pk_va["pairs"], u_va, 0.0))

    contrast_rows = []
    va_blocks = [r["block_id"] for r in pk_va["rows"]]
    for pol, sc in scored_map.items():
        if pol != "rgr_v1":
            contrast_rows.append({"policy": pol, "baseline": "rgr_v1", **evaluation.paired_contrast(sc["per_paper"], scored_map["rgr_v1"]["per_paper"], va_blocks, n_boot, seed, ci)})

    _write_csv(run_dir / "summary.csv", summary_rows)
    _write_csv(run_dir / "contrasts.csv", contrast_rows)
    _write_csv(run_dir / "weights_summary.csv", w_rows)
    write_text_atomic(run_dir / "feature_manifest.json", json.dumps(fm, indent=2) + "\n")
    write_text_atomic(run_dir / "folds.json", json.dumps({"n_folds": n_folds, "blocks": pk_tr["blocks"], "folds": [int(f) for f in folds_tr]}) + "\n")
    with gzip.GzipFile(run_dir / "per_paper.jsonl.gz", "wb", mtime=0) as fh:
        fh.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pp_all).encode("utf-8"))

    card = write_run_card(run_dir, written={"n_policies": len(summary_rows), "per_paper_rows": len(pp_all)}, headline={"n_fixture_papers": int(cfg["n_fixture_papers"])})
    lines = [f"# {card['run_id']}", "", "CPU fixture smoke run for Selector V3-A (A0-A6; no real-data fitting).", "",
             f"- schema_version: {SCHEMA_VERSION}", f"- feature_schema_hash: {fm['schema_hash']}", "",
             "| condition | policy | tau | m | h | recall_pct | net_m | kept_perfect | lost_perfect |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary_rows:
        tstr = "" if r["tau"] is None else f"{r['tau']}"
        lines.append(f"| {r['condition']} | {r['policy']} | {tstr} | {r['m']} | {r['h']} | {r['recall_pct']:.3f} | {r['net_m']} | {r['kept_perfect']} | {r['lost_perfect']} |")
    write_text_atomic(run_dir / "README.md", "\n".join(lines) + "\n")
    write_run_card(run_dir, status=COMPLETE)
    return run_dir
