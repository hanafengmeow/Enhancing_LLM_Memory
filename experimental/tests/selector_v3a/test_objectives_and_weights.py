"""Stage 2 TDD tests for A1-A3 weighting, separated objectives, and L1-L4 verifier."""

from __future__ import annotations

import numpy as np
import pytest

from experimental.selector_v3a import evaluation, features, objectives, proposals, weights


def test_a1_a2_a3_weighting_and_effective_counts():
    """A1 equalizes total weight per paper; A2 keeps unchanged strictly positive; A3 mines build-only OOF hard rows."""
    item_ids = ["p1", "p1", "p1", "p2"]
    w1 = weights.paper_equal_weights(item_ids)
    assert w1.shape == (4,) and np.isclose(w1.mean(), 1.0)
    assert np.isclose(w1[:3].sum(), w1[3:].sum())
    assert 1.0 < weights.kish_effective_n(w1) < 4.0

    # A2: class weights keep unchanged (y_cls == 0) strictly positive and never drop unchanged rows
    y_cls = np.array([1, 0, 0, 0, 0, -1, 0, 0, 0, 0])
    w2 = weights.class_weights(y_cls, scheme="balanced_keep_zero", zero_floor=0.25)
    assert np.all(w2 > 0.0) and np.all(w2[y_cls == 0] >= 0.25)
    assert w2[y_cls == 1].mean() > w2[y_cls == 0].mean()
    with pytest.raises(ValueError, match="zero_floor"):
        weights.class_weights(y_cls, zero_floor=0.0)

    # A3: hard-example mining uses build-only OOF predictions deterministically
    oof = np.array([0.0, 0.2, 0.01, -0.02, 0.5, -0.4])
    y_true = np.array([0.5, 0.2, 0.0, 0.0, 0.0, -0.4])
    wh_a = weights.mine_hard_weights(oof, y_true, top_frac=0.34, boost=2.5)
    wh_b = weights.mine_hard_weights(oof, y_true, top_frac=0.34, boost=2.5)
    assert np.allclose(wh_a, wh_b) and np.isclose(wh_a.mean(), 1.0)
    assert wh_a[0] > wh_a[1]  # largest residual gets boosted

    # Pooled view weights across repeated (paper, model, k) views
    pids = ["p1", "p1", "p2", "p3", "p3", "p3"]
    mods = ["qwen3-32b", "qwen3-32b", "qwen3-32b", "qwen2.5-72b", "qwen2.5-72b", "llama-3.3-70b"]
    ks = [8, 16, 32, 32, 32, 32]
    wp, summary = weights.pooled_view_weights(pids, mods, ks, mode="paper_equal")
    assert summary["raw_rows"] == 6 and summary["unique_papers"] == 3
    assert np.isclose(wp[:2].sum(), wp[2:3].sum()) and np.isclose(wp[2:3].sum(), wp[3:].sum())

    # Block fold assignment keeps all views of same paper/block together
    folds = weights.assign_block_folds(["b1", "b1", "b2", "b3", "b3"], n_folds=3, seed=42)
    assert folds[0] == folds[1] and folds[3] == folds[4]
    with pytest.raises(ValueError, match="overlap"):
        weights.assert_disjoint_blocks(["b1", "b2"], ["b2", "b3"])

    # Leave-one-model-out holds out entire target model
    tr_mask, ev_mask = weights.leave_one_model_out_mask(mods, "qwen2.5-72b")
    assert ev_mask.sum() == 2 and tr_mask.sum() == 4 and not np.any(tr_mask & ev_mask)


def test_separated_objectives_sample_weight_and_schema_hash_guard():
    """delta_m, delta_recall, and 3-class objectives fit with sample_weight and reject misordered predict schema."""
    rng = np.random.default_rng(7)
    n, d = 140, len(features.V2_58_FEATURES)
    X = rng.normal(size=(n, d))
    y_rec = 0.04 * X[:, 5] - 0.02 * X[:, 2] + 0.01 * rng.normal(size=n)
    y_m = np.where(y_rec > 0.03, 1, np.where(y_rec < -0.03, -1, 0)).astype(int)
    y_cls = y_m.copy()
    w = weights.class_weights(y_cls, zero_floor=0.3)
    names = features.V2_58_FEATURES

    for obj, est in (
        ("delta_m", "ridge"), ("delta_m", "hgb"),
        ("delta_recall", "ridge"), ("delta_recall", "hgb"),
        ("gain_loss_cls", "logistic"), ("gain_loss_cls", "hgb"),
    ):
        fitted = objectives.fit_objective(X, y_m, y_rec, y_cls, names, objective=obj, estimator=est, sample_weight=w, seed=7)
        assert fitted["schema_hash"] == features.feature_schema_hash(names)
        pred = objectives.predict_objective_utility(fitted, X, names, lam=1.5)
        assert pred.shape == (n,) and np.all(np.isfinite(pred))
        with pytest.raises(ValueError, match="schema"):
            objectives.predict_objective_utility(fitted, X, tuple(reversed(names)))

    # Cross-fit OOF and tau=0.0 vs historical -0.005 comparison
    folds = weights.assign_block_folds([f"b_{i // 2}" for i in range(n)], n_folds=4, seed=42)
    oof = objectives.cross_fit_objective(X, y_m, y_rec, y_cls, names, folds, objective="delta_recall", estimator="ridge", sample_weight=w, seed=42)
    assert oof.shape == (n,) and np.all(np.isfinite(oof))


def test_l1_l4_evaluation_slices_and_totals_verifier():
    """Evaluator tracks M, M_strict, H, Coverage, Recall, perfect retention, high-cit slice, and catches corruption."""
    papers = [
        {"paper_id": "p1", "block_id": "b1", "part": "tune", "citation_bin": "1025-2048",
         "greedy_text": "Ann Lee; Wrong X", "greedy_finish": "stop", "gold": {"authors": ["Ann Lee", "Bo Park"]}},
        {"paper_id": "p2", "block_id": "b2", "part": "tune", "citation_bin": "0-2",
         "greedy_text": "Cy Kim", "greedy_finish": "stop", "gold": {"authors": ["Cy Kim"]}},
    ]
    outs = [
        {"paper_id": "p1", "text": "Ann Lee; Bo Park", "finish_reason": "stop", "n_accepted": 1, "fallback": False},
        {"paper_id": "p2", "text": "Cy Kim", "finish_reason": "stop", "n_accepted": 0, "fallback": False},
    ]
    scored = evaluation.score_policy_outputs(papers, outs)
    s = scored["summary"]
    assert s["m"] == 3 and s["h"] == 0 and s["recovered"] == 1 and s["lost"] == 0 and s["net_m"] == 1
    assert s["kept_perfect"] == 1 and s["lost_perfect"] == 0 and s["recall_pct"] == pytest.approx(100.0)
    assert "group" not in scored["per_paper"][0]

    slices = evaluation.compute_citation_slices("smoke", "qwen3-32b_k8", "test_pol", papers, scored["per_paper"])
    snames = {r["slice"] for r in slices}
    assert {"all", "high_cit_gt512", "cold_le32", "greedy_perfect_only"} <= snames

    evaluation.verify_per_paper_totals(s, scored["per_paper"])
    bad_summary = {**s, "net_m": 99}
    with pytest.raises(ValueError, match="net_m"):
        evaluation.verify_per_paper_totals(bad_summary, scored["per_paper"])


def test_eval_strict_alignment_guards_and_13_citation_bins_plus_gt1024():
    """score_policy_fast and paired_contrast reject length/order/block mismatches; slices cover all 13 bins + >1024."""
    papers = [
        {"paper_id": "p1", "block_id": "b1", "part": "tune", "citation_bin": "1025-2048",
         "greedy_text": "Ann Lee; Wrong X", "greedy_finish": "stop", "gold": {"authors": ["Ann Lee", "Bo Park"]}},
        {"paper_id": "p2", "block_id": "b2", "part": "tune", "citation_bin": "0-2",
         "greedy_text": "Cy Kim", "greedy_finish": "stop", "gold": {"authors": ["Cy Kim"]}},
    ]
    outs = [
        {"paper_id": "p1", "text": "Ann Lee; Bo Park", "finish_reason": "stop", "n_accepted": 1, "fallback": False},
        {"paper_id": "p2", "text": "Cy Kim", "finish_reason": "stop", "n_accepted": 0, "fallback": False},
    ]
    with pytest.raises(ValueError, match="length"):
        evaluation.score_policy_fast(papers, outs[:1])
    with pytest.raises(ValueError, match="mismatch"):
        evaluation.score_policy_fast(papers, list(reversed(outs)))

    scored_a = evaluation.score_policy_outputs(papers, outs)["per_paper"]
    scored_b = evaluation.score_policy_outputs(papers, outs)["per_paper"]
    with pytest.raises(ValueError, match="length"):
        evaluation.paired_contrast(scored_a, scored_b[:1], ["b1", "b2"], 10, 42, 0.95)
    with pytest.raises(ValueError, match="paper_id"):
        evaluation.paired_contrast(scored_a, list(reversed(scored_b)), ["b1", "b2"], 10, 42, 0.95)
    with pytest.raises(ValueError, match="block_id"):
        evaluation.paired_contrast(scored_a, scored_b, ["b_wrong", "b2"], 10, 42, 0.95)

    assert len(evaluation.CITATION_BINS_13) == 13
    slices = evaluation.compute_citation_slices("smoke", "qwen3-32b_k8", "pol", papers, scored_a)
    snames = {r["slice"] for r in slices}
    assert "high_cit_gt1024" in snames
    assert "high_cit_gt512" in snames
    for b in evaluation.CITATION_BINS_13:
        assert f"bin:{b}" in snames

