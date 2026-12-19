"""Real CPU Paper study entrypoint: 9-view joint, full-K model LOMO, A0-A3 controls, and frozen judges."""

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

from .. import SCHEMA_VERSION, evaluation, features, objectives, pipeline, proposals, weights
from . import judge as jmod

EXPERIMENT, STUDY = "experimental", "selector_v3a"
WORKTREE_ROOT = Path(__file__).resolve().parents[5]
REAL_VIEWS_V1 = (WORKTREE_ROOT / "experimental/data/inputs/selector_v3a/views_v1").resolve()
ALL_MODELS = ("qwen3-32b", "qwen2.5-72b", "llama-3.3-70b")
ALL_KS = (8, 16, 32)
ALL_CELLS: tuple[tuple[str, int], ...] = tuple((m, k) for m in ALL_MODELS for k in ALL_KS)
CONFIG_KEYS = (
    "model", "tag", "fixture_mode", "allow_real_fit", "split_version", "feature_set",
    "seed", "folds", "n_boot", "ci_level", "max_rematch_challengers", "tau_grid",
    "estimator", "objective", "ridge_alpha_mode", "fixed_alpha", "alpha_grid", "views_subdir",
)


def _load_cfg(exp_path: str | Path) -> dict:
    p = Path(exp_path).resolve()
    if not p.is_file(): raise ConfigError(f"no experiment config {exp_path}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    check_keys(cfg, CONFIG_KEYS, p.name)
    missing = [k for k in CONFIG_KEYS if k not in cfg]
    if missing: raise ConfigError(f"{p.name}: missing keys {missing}")
    return {**cfg, "file": p}


def load_exported_views(views_root: str | Path, cells: tuple[tuple[str, int], ...] = ALL_CELLS,
                        parts: tuple[str, ...] = ("build", "tune")) -> dict[tuple[str, int], list[dict]]:
    """Load complete label-separated views_v1 cells, keeping gold/citation strictly for offline labeling/eval."""
    if any(pt == "test" for pt in parts):
        raise ValueError("load_exported_views refuses test split")
    vroot = Path(views_root)
    out: dict[tuple[str, int], list[dict]] = {}
    for m, k in cells:
        cdir = vroot / f"{m}_k{k}"
        comp_f = cdir / "COMPLETE.json"
        if not comp_f.is_file() or json.loads(comp_f.read_text(encoding="utf-8")).get("status") != "COMPLETE":
            raise ValueError(f"cell {cdir.name}: missing or incomplete COMPLETE.json")
        rows: list[dict] = []
        with gzip.open(cdir / "items_enriched.jsonl.gz", "rt", encoding="utf-8") as fi, \
             gzip.open(cdir / "gold_and_meta.jsonl.gz", "rt", encoding="utf-8") as fg:
            for li, lg in zip(fi, fg):
                it, gm = json.loads(li), json.loads(lg)
                pid, part = it["paper_id"], it["part"]
                if part == "test":
                    raise ValueError(f"test row {pid} found in {cdir.name}")
                if pid != gm["paper_id"] or part != gm["part"]:
                    raise ValueError(f"{cdir.name}: misaligned items_enriched vs gold_and_meta on {pid}")
                if part not in parts:
                    continue
                rows.append({
                    "paper_id": pid, "block_id": it["block_id"], "part": part, "citation_bin": gm["citation_bin"],
                    "model": m, "k": int(k), "greedy_text": it["greedy_text"], "greedy_finish": it["greedy_finish"],
                    "gold": gm["gold"], "options": it["options"],
                })
        out[(m, int(k))] = rows
    return out


def _pack(vrows: list[dict], max_rem: int, feature_set: str) -> dict:
    recs = [proposals.build_paper_record(r["paper_id"], r["greedy_text"], r["greedy_finish"], r["options"], r["k"]) for r in vrows]
    ps = [proposals.build_expanded_pairs(rec, max_challengers=max_rem, strict_freq=False) for rec in recs]
    X, names = features.pair_feature_matrix(recs, ps, feature_set=feature_set)
    y_m, y_rec, y_cls, pids, mods, ks, blks, pkeys = [], [], [], [], [], [], [], []
    for r, rec, plist in zip(vrows, recs, ps):
        for lab in proposals.label_pair_outcomes(rec, plist, r["gold"]["authors"]):
            y_m.append(lab["delta_m"]); y_rec.append(lab["delta_recall"]); y_cls.append(lab["y_cls"])
            pids.append(r["paper_id"]); mods.append(r["model"]); ks.append(int(r["k"])); blks.append(r["block_id"])
            pkeys.append((rec["paper_id"], int(lab["slot"]), int(lab["old_opt"]), int(lab["new_opt"])))
    return {"rows": vrows, "records": recs, "pairs": ps, "pair_keys": pkeys, "X": X, "names": names,
            "y_m": np.asarray(y_m, dtype=np.float64), "y_rec": np.asarray(y_rec, dtype=np.float64),
            "y_cls": np.asarray(y_cls, dtype=int), "pids": pids, "models": mods, "ks": ks, "blocks": blks}


def _write_csv(file: Path, rows: list[dict]) -> None:
    if not rows: write_text_atomic(file, ""); return
    with file.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def _record(ctx: dict, cond: str, policy: str, eval_m: str, eval_k: int, train_models: str,
            train_ks: str, pk_ev: dict, tau: float | None, outs: list[dict]) -> dict:
    sc = evaluation.score_policy_outputs(pk_ev["rows"], outs)
    evaluation.verify_per_paper_totals(sc["summary"], sc["per_paper"])
    ctx["scored"][(eval_m, eval_k, policy)] = (sc, [r["block_id"] for r in pk_ev["rows"]])
    ctx["summary"].append({"condition": cond, "policy": policy, "eval_model": eval_m, "eval_k": eval_k,
                           "train_models": train_models, "train_ks": train_ks, "tau": tau, **sc["summary"]})
    ctx["slices"].extend(evaluation.compute_citation_slices("starts_choice", f"{eval_m}_k{eval_k}", policy, pk_ev["rows"], sc["per_paper"]))
    ctx["per_paper"].extend({**r, "condition": cond, "policy": policy, "model": eval_m, "k": eval_k} for r in sc["per_paper"])
    return sc["summary"]


def _fit_and_tune(pk_tr: dict, objective: str, estimator: str, w_vec, n_folds: int,
                  seed: int, tau_grid: list[float], alpha_mode: str = "block_cv",
                  fixed_alpha: float = 10.0, alpha_grid: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)) -> tuple[dict, float, str]:
    folds = weights.assign_block_folds(pk_tr["blocks"], n_folds=n_folds, seed=seed)
    sel_alpha, cv_mode = float(fixed_alpha), "fixed"
    if estimator == "ridge" and alpha_mode == "block_cv":
        sel_alpha, info = objectives.select_ridge_alpha_block_cv(
            pk_tr["X"], pk_tr["y_m"], pk_tr["y_rec"], pk_tr["y_cls"], pk_tr["names"], folds, objective,
            alphas=alpha_grid, sample_weight=w_vec, seed=seed,
        )
        cv_mode = info["cv_mode"]
    elif estimator != "ridge":
        cv_mode = "not_applicable"
    oof = objectives.cross_fit_objective(pk_tr["X"], pk_tr["y_m"], pk_tr["y_rec"], pk_tr["y_cls"],
                                         pk_tr["names"], folds, objective, estimator, sample_weight=w_vec, seed=seed, alpha=sel_alpha)
    tau, _ = objectives.tune_threshold_oof(pk_tr["rows"], pk_tr["records"], pk_tr["pairs"], oof, tau_grid, pair_keys=pk_tr["pair_keys"])
    fitted = objectives.fit_objective(pk_tr["X"], pk_tr["y_m"], pk_tr["y_rec"], pk_tr["y_cls"],
                                      pk_tr["names"], objective, estimator, sample_weight=w_vec, seed=seed, alpha=sel_alpha)
    return fitted, tau, cv_mode


def run_paper_study(exp_path: str | Path, *, views_root: str | Path | None = None,
                    tag: str | None = None, allow_real_fit: bool = False) -> Path:
    """Run unified Paper CPU study (9-view joint, full-K model LOMO, A0-A3 controls, serialized frozen judges)."""
    use_experiment(EXPERIMENT)
    cfg = _load_cfg(exp_path)
    if not bool(cfg["fixture_mode"]) and not (allow_real_fit and bool(cfg["allow_real_fit"])):
        raise ValueError("Real-data fitting is locked pending Codex entrypoint review (allow_real_fit=False)")
    seed, n_folds, n_boot = int(cfg["seed"]), int(cfg["folds"]), int(cfg["n_boot"])
    ci, max_rem = float(cfg["ci_level"]), int(cfg["max_rematch_challengers"])
    fset, obj, est = str(cfg["feature_set"]), str(cfg["objective"]), str(cfg["estimator"])
    a_mode, a_fix, a_grid = str(cfg["ridge_alpha_mode"]), float(cfg["fixed_alpha"]), tuple(float(x) for x in cfg["alpha_grid"])
    tau_grid = [float(t) for t in cfg["tau_grid"]]
    vroot = Path(views_root) if views_root else (WORKTREE_ROOT / cfg["views_subdir"])
    if bool(cfg["fixture_mode"]):
        if views_root is None:
            syn_all = pipeline._make_synthetic_views(36, seed=seed)
            raw = {c: [r for r in syn_all if r["model"] == c[0] and int(r["k"]) == c[1]] for c in ALL_CELLS}
        else:
            vr = Path(views_root).resolve()
            if vr == REAL_VIEWS_V1 or REAL_VIEWS_V1 in vr.parents:
                raise ValueError("fixture_mode=true refuses real views_v1 directory")
            raw = load_exported_views(vroot, ALL_CELLS, parts=("build", "tune"))
    else:
        raw = load_exported_views(vroot, ALL_CELLS, parts=("build", "tune"))

    settings = {k: v for k, v in cfg.items() if k != "file"}
    settings["schema_version"], settings["is_smoke"] = SCHEMA_VERSION, bool(cfg["fixture_mode"])
    run_dir = new_run_dir(STUDY, cfg["model"], tag or cfg["tag"])
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(cfg["file"]), inputs=[], upstream_runs=[])

    build_by_cell = {c: [r for r in rows if r["part"] == "build"] for c, rows in raw.items()}
    tune_pk = {c: _pack([r for r in rows if r["part"] == "tune"], max_rem, fset) for c, rows in raw.items()}
    ctx = {"scored": {}, "summary": [], "slices": [], "per_paper": []}
    j_rows, w_rows = [], []

    # Rule controls on ALL 9 (model, k) tune views
    for (m, k), pk_m in tune_pk.items():
        _record(ctx, "rule", f"greedy__{m}_k{k}", m, k, "none", "none", pk_m, None,
                [proposals.apply_keep_replace(r, p, mode="greedy") for r, p in zip(pk_m["records"], pk_m["pairs"])])
        _record(ctx, "rule", f"rgr_v1__{m}_k{k}", m, k, "none", "none", pk_m, None,
                [proposals.apply_keep_replace(r, proposals.strict_zip_pairs(r), mode="rgr_v1") for r in pk_m["records"]])
        _record(ctx, "rule", f"rgr_v1_rematch__{m}_k{k}", m, k, "none", "none", pk_m, None,
                [proposals.apply_rgr_rematch(r, max_rem) for r in pk_m["records"]])
        _record(ctx, "rule", f"rgr_unlocked_rule__{m}_k{k}", m, k, "none", "none", pk_m, None,
                [proposals.apply_rgr_unlocked_rule(r, max_rem) for r in pk_m["records"]])

    # Single-factor A0-A3 on qwen3-32b K32
    pk_q32 = _pack(build_by_cell[("qwen3-32b", 32)], max_rem, fset)
    va_q32 = tune_pk[("qwen3-32b", 32)]
    weights.assert_disjoint_blocks(pk_q32["blocks"], va_q32["blocks"])
    fm = features.audit_feature_matrix(pk_q32["X"], pk_q32["names"])
    w_a1 = weights.paper_equal_weights(pk_q32["pids"])
    w_a2 = weights.class_weights(pk_q32["y_cls"], zero_floor=0.25)
    folds_q32 = weights.assign_block_folds(pk_q32["blocks"], n_folds=n_folds, seed=seed)
    oof_a1 = objectives.cross_fit_objective(pk_q32["X"], pk_q32["y_m"], pk_q32["y_rec"], pk_q32["y_cls"],
                                            pk_q32["names"], folds_q32, "delta_recall", "ridge", sample_weight=w_a1, seed=seed)
    w_a3 = weights.mine_hard_weights(oof_a1, pk_q32["y_rec"], base_weights=w_a1, top_frac=0.25, boost=2.0)
    for cond, w_vec, o_i, e_i in (
        ("A0_ref", None, "delta_recall", "ridge"), ("A0_obj_delta_m", None, "delta_m", "ridge"),
        ("A0_cls_unweighted", None, "gain_loss_cls", "logistic"), ("A1_paper_eq", w_a1, "delta_recall", "ridge"),
        ("A2_ridge_cls_w", w_a2, "delta_recall", "ridge"), ("A2_cls_weighted", w_a2, "gain_loss_cls", "logistic"),
        ("A3_hard_over_A1", w_a3, "delta_recall", "ridge"),
    ):
        fitted, tau, cvm = _fit_and_tune(pk_q32, o_i, e_i, w_vec, n_folds, seed, tau_grid, a_mode, a_fix, a_grid)
        u_va = objectives.predict_objective_utility(fitted, va_q32["X"], va_q32["names"])
        w_rows.append({"condition": cond, "train_models": "qwen3-32b", "train_ks": "32", "selected_alpha": fitted.get("alpha"), "alpha_cv_mode": cvm,
                       "raw_rows": len(pk_q32["pids"]), "unique_papers": len(set(pk_q32["pids"])), "kish_n_eff": fitted["kish_n_eff"]})
        _record(ctx, cond, f"{cond}__{o_i}_{e_i}__qwen3-32b_k32", "qwen3-32b", 32, "qwen3-32b", "32",
                va_q32, tau, objectives.apply_bipartite_outputs(va_q32["records"], va_q32["pairs"], u_va, tau, pair_keys=va_q32["pair_keys"]))

    # A4 (Qwen3 K8/16/32) evaluated on Qwen3 K8/16/32
    a4_rows = [r for k in ALL_KS for r in build_by_cell[("qwen3-32b", k)]]
    pk_a4 = _pack(a4_rows, max_rem, fset)
    w_a4, ws_a4 = weights.pooled_view_weights(pk_a4["pids"], pk_a4["models"], pk_a4["ks"], mode="paper_equal")
    fit_a4, tau_a4, cvm_a4 = _fit_and_tune(pk_a4, obj, est, w_a4, n_folds, seed, tau_grid, a_mode, a_fix, a_grid)
    w_rows.append({"condition": "A4_qwen3_k", "train_models": "qwen3-32b", "train_ks": "8,16,32", "selected_alpha": fit_a4.get("alpha"), "alpha_cv_mode": cvm_a4,
                   "raw_rows": ws_a4["raw_rows"], "unique_papers": ws_a4["unique_papers"], "kish_n_eff": ws_a4["kish_n_eff"]})
    for k in ALL_KS:
        pk_ev = tune_pk[("qwen3-32b", k)]
        weights.assert_disjoint_blocks(pk_a4["blocks"], pk_ev["blocks"])
        u_ev = objectives.predict_objective_utility(fit_a4, pk_ev["X"], pk_ev["names"])
        _record(ctx, "A4_qwen3_k", f"A4_qwen3_k__qwen3-32b_k{k}", "qwen3-32b", k, "qwen3-32b", "8,16,32",
                pk_ev, tau_a4, objectives.apply_bipartite_outputs(pk_ev["records"], pk_ev["pairs"], u_ev, tau_a4, pair_keys=pk_ev["pair_keys"]))

    # Protocol (1): ONE frozen judge trained on ALL 9 build views, scored separately on ALL 9 tune views
    all9_rows = [r for c in ALL_CELLS for r in build_by_cell[c]]
    pk_all9 = _pack(all9_rows, max_rem, fset)
    w_all9, ws_all9 = weights.pooled_view_weights(pk_all9["pids"], pk_all9["models"], pk_all9["ks"], mode="paper_equal")
    fit_all9, tau_all9, cvm_all9 = _fit_and_tune(pk_all9, obj, est, w_all9, n_folds, seed, tau_grid, a_mode, a_fix, a_grid)
    j_all9 = jmod.build_frozen_judge(fit_all9, tau_all9, condition="A6_joint_all9", train_models=list(ALL_MODELS),
                                     train_ks=list(ALL_KS), split_version=str(cfg["split_version"]),
                                     max_challengers=max_rem, strict_freq=False, feature_set=fset, alpha_cv_mode=cvm_all9)
    jm = jmod.save_frozen_judge(j_all9, run_dir, "a6_joint_all9")
    j_rows.append(jm)
    j_reloaded = jmod.load_frozen_judge(run_dir / jm["file"])
    w_rows.append({"condition": "A6_joint_all9", "train_models": jm["train_models"], "train_ks": jm["train_ks"], "selected_alpha": fit_all9.get("alpha"), "alpha_cv_mode": cvm_all9,
                   "raw_rows": ws_all9["raw_rows"], "unique_papers": ws_all9["unique_papers"], "kish_n_eff": ws_all9["kish_n_eff"]})
    for (m, k), pk_ev in tune_pk.items():
        weights.assert_disjoint_blocks(pk_all9["blocks"], pk_ev["blocks"])
        outs, _ = jmod.score_view_with_judge(j_reloaded, pk_ev["rows"])
        s_j = _record(ctx, "A6_joint_all9", f"A6_joint_all9__{m}_k{k}", m, k, jm["train_models"], jm["train_ks"], pk_ev, tau_all9, outs)
        eq_outs = proposals.apply_equal_budget_rule(pk_ev["records"], int(s_j["n_edits"]), max_challengers=max_rem)
        _record(ctx, "equal_budget_rule", f"equal_budget_to_A6__{m}_k{k}", m, k, "none", "none", pk_ev, None, eq_outs)

    # Protocol (2): Full-K model-level LOMO for A5 (K32) and A6 (all 3 K), evaluating ALL 3 K per target model
    for mode, pfx, ks_tr in (("A5_models_k32", "A5", (32,)), ("A6_all9", "A6", ALL_KS)):
        for tgt in ALL_MODELS:
            tr_mods = [m for m in ALL_MODELS if m != tgt]
            tr_rows = [r for m in tr_mods for k in ks_tr for r in build_by_cell[(m, k)]]
            pk_p = _pack(tr_rows, max_rem, fset)
            assert tgt not in set(pk_p["models"]), f"LOMO leak: {tgt}"
            wp, wsp = weights.pooled_view_weights(pk_p["pids"], pk_p["models"], pk_p["ks"], mode="paper_equal")
            fit_p, tau_p, cvm_p = _fit_and_tune(pk_p, obj, est, wp, n_folds, seed, tau_grid, a_mode, a_fix, a_grid)
            cname = f"{pfx}_lomo_{tgt}"
            tr_m_str, tr_k_str = ",".join(sorted(tr_mods)), ",".join(str(x) for x in ks_tr)
            w_rows.append({"condition": cname, "train_models": tr_m_str, "train_ks": tr_k_str, "selected_alpha": fit_p.get("alpha"), "alpha_cv_mode": cvm_p,
                           "raw_rows": wsp["raw_rows"], "unique_papers": wsp["unique_papers"], "kish_n_eff": wsp["kish_n_eff"]})
            j_lomo = jmod.build_frozen_judge(fit_p, tau_p, condition=cname, train_models=tr_mods, train_ks=list(ks_tr),
                                             split_version=str(cfg["split_version"]), max_challengers=max_rem,
                                             strict_freq=False, feature_set=fset, alpha_cv_mode=cvm_p)
            if pfx == "A6":
                jml = jmod.save_frozen_judge(j_lomo, run_dir, f"a6_lomo_{tgt}")
                j_rows.append(jml)
                j_lomo = jmod.load_frozen_judge(run_dir / jml["file"])
            for k in ALL_KS:
                pk_ev = tune_pk[(tgt, k)]
                weights.assert_disjoint_blocks(pk_p["blocks"], pk_ev["blocks"])
                outs, _ = jmod.score_view_with_judge(j_lomo, pk_ev["rows"])
                _record(ctx, cname, f"{cname}__{tgt}_k{k}", tgt, k, tr_m_str, tr_k_str, pk_ev, tau_p, outs)

    contrasts = []
    for (em, ek, pol), (sc, blks) in ctx["scored"].items():
        ref = f"rgr_v1__{em}_k{ek}"
        if pol != ref:
            contrasts.append({"eval_model": em, "eval_k": ek, "policy": pol, "baseline": ref,
                              **evaluation.paired_contrast(sc["per_paper"], ctx["scored"][(em, ek, ref)][0]["per_paper"], blks, n_boot, seed, ci)})
    p3, p1 = "A3_hard_over_A1__delta_recall_ridge__qwen3-32b_k32", "A1_paper_eq__delta_recall_ridge__qwen3-32b_k32"
    sc3, b3 = ctx["scored"][("qwen3-32b", 32, p3)]
    contrasts.append({"eval_model": "qwen3-32b", "eval_k": 32, "policy": p3, "baseline": p1,
                      **evaluation.paired_contrast(sc3["per_paper"], ctx["scored"][("qwen3-32b", 32, p1)][0]["per_paper"], b3, n_boot, seed, ci)})

    _write_csv(run_dir / "summary.csv", ctx["summary"])
    _write_csv(run_dir / "contrasts.csv", contrasts)
    _write_csv(run_dir / "slice_summary.csv", ctx["slices"])
    _write_csv(run_dir / "weights_summary.csv", w_rows)
    _write_csv(run_dir / "judge_manifest.csv", j_rows)
    _write_csv(run_dir / "feature_manifest.csv", [{"name": n, "variance": fm["variances"][n], "missing_rate": fm["missing_rates"][n],
                                                   "constant": int(n in fm["constant_cols"]), "dropped": int(n in fm["dropped_cols"])} for n in fm["ordered_names"]])
    with gzip.GzipFile(run_dir / "per_paper.jsonl.gz", "wb", mtime=0) as fh:
        fh.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ctx["per_paper"]).encode("utf-8"))

    compact_fm = {"n_cols": fm["n_cols"], "schema_hash": fm["schema_hash"], "ordered_names": fm["ordered_names"], "dropped_cols": fm["dropped_cols"]}
    card = write_run_card(run_dir, written={"n_policies": len(ctx["summary"]), "per_paper_rows": len(ctx["per_paper"]), "n_judges": len(j_rows)},
                          headline={"joint_views_evaluated": 9, "lomo_views_per_model": 3, "is_fixture": bool(cfg["fixture_mode"])},
                          feature_manifest=compact_fm, judges=j_rows)
    lines = [f"# {card['run_id']}", "", "Unified Paper CPU study (9-view joint, full-K model LOMO, A0-A3 controls, serialized frozen judges).", "",
             f"- schema_version: {SCHEMA_VERSION}", f"- feature_schema_hash: {fm['schema_hash']}", "",
             "| condition | eval | train_models | train_ks | tau | m | h | recall_pct | net_m | n_edits |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in ctx["summary"]:
        tau_s = "" if r["tau"] is None else f"{r['tau']:.4f}"
        lines.append(f"| {r['condition']} | {r['eval_model']}_k{r['eval_k']} | {r['train_models']} | {r['train_ks']} | {tau_s} | {r['m']} | {r['h']} | {r['recall_pct']:.3f} | {r['net_m']} | {r['n_edits']} |")
    write_text_atomic(run_dir / "README.md", "\n".join(lines) + "\n")
    write_run_card(run_dir, status=COMPLETE)
    return run_dir
