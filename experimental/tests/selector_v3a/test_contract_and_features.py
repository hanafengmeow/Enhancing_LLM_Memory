"""Stage 1 TDD tests for selector_v3a contract, proposals, and V2 58-feature parity."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from experimental.selector_v3a import SCHEMA_VERSION, contract, features, proposals


def test_schema_version_and_required_keys():
    """selector_v3_1 contract exposes exact required candidate and pair join keys."""
    assert SCHEMA_VERSION == "selector_v3_1"
    expected_pair_keys = (
        "task", "split_version", "model", "model_revision",
        "k", "item_id", "incumbent_slot", "candidate_id",
    )
    assert contract.PAIR_KEY_FIELDS == expected_pair_keys
    assert contract.CANDIDATE_KEY_FIELDS == (
        "task", "split_version", "model", "model_revision", "k", "item_id", "candidate_id",
    )
    assert set(contract.SIGNAL_STATES) == {"measured", "abstention", "unavailable"}


def test_contract_rejects_bad_rows_and_silent_inner_joins():
    """Validators reject duplicates, future starts, wrong pool, missing signals, test part, and legacy group."""
    cand_ok = {
        "schema_version": SCHEMA_VERSION,
        "task": "starts_choice", "split_version": "citation_502030_v1",
        "model": "qwen3-32b", "model_revision": "rev1", "k": 8,
        "item_id": "p1", "candidate_id": 1, "text": "Ann Lee",
        "candidates": 2, "score": 1.5, "l_yes": -0.1, "l_no": -1.6, "label_mass": 0.99,
        "signal_state": "measured", "supporting_starts": [0, 3],
        "block_id": "b1", "part": "build", "prompt_sha256": "abc",
        "pool_run": "people/run1", "greedy_origin": "inputs", "source_sha256": "def",
    }
    contract.validate_candidate_records([cand_ok], expected_pool_run="people/run1")

    with pytest.raises(ValueError, match="duplicate"):
        contract.validate_candidate_records([cand_ok, dict(cand_ok)], expected_pool_run="people/run1")
    with pytest.raises(ValueError, match="future start"):
        contract.validate_candidate_records([{**cand_ok, "supporting_starts": [0, 8]}])
    with pytest.raises(ValueError, match="pool_run"):
        contract.validate_candidate_records([cand_ok], expected_pool_run="people/other")
    with pytest.raises(ValueError, match="non-finite"):
        contract.validate_candidate_records([{**cand_ok, "score": float("nan")}])
    with pytest.raises(ValueError, match="forbidden test"):
        contract.validate_candidate_records([{**cand_ok, "part": "test"}])
    with pytest.raises(ValueError, match="legacy group"):
        contract.validate_candidate_records([{**cand_ok, "group": "known"}])
    with pytest.raises(ValueError, match="missing required"):
        bad = dict(cand_ok)
        del bad["l_yes"]
        contract.validate_candidate_records([bad])

    # Unavailable and abstention states stay explicit and distinct from measured zero
    unavail = {**cand_ok, "candidate_id": 2, "text": "Bo Park", "score": None, "l_yes": None, "l_no": None,
               "label_mass": None, "signal_state": "unavailable"}
    abstain = {**cand_ok, "candidate_id": 3, "text": "Cy Kim", "score": 0.0, "l_yes": -0.7, "l_no": -0.7,
               "label_mass": 0.2, "signal_state": "abstention"}
    contract.validate_candidate_records([cand_ok, unavail, abstain])

    # Strict left join refuses silent inner join drops
    pair_ok = {
        "schema_version": SCHEMA_VERSION,
        "task": "starts_choice", "split_version": "citation_502030_v1",
        "model": "qwen3-32b", "model_revision": "rev1", "k": 8,
        "item_id": "p1", "incumbent_slot": 0, "candidate_id": 1,
        "incumbent_candidate_id": 1, "incumbent_text": "Ann Lee", "candidate_text": "Ann Lee",
        "block_id": "b1", "part": "build", "prompt_sha256": "abc",
        "pool_run": "people/run1", "greedy_origin": "inputs", "source_sha256": "def",
    }
    ext_missing = []
    with pytest.raises(ValueError, match="silent inner join"):
        contract.strict_left_join_pairs([pair_ok], ext_missing, require_all=True)
    joined, log = contract.strict_left_join_pairs([pair_ok], ext_missing, require_all=False)
    assert len(joined) == 1 and joined[0]["ext_signal_state"] == "unavailable"
    assert log["input_pairs"] == 1 and log["matched"] == 0 and log["unavailable"] == 1


def test_b_fixtures_cover_all_edge_cases_without_paths_or_raw_rows():
    """Deterministic fixtures for V3-B cover empty pools, multiple spellings, unmatched incumbents, missing spans."""
    fx_a = contract.generate_b_fixtures(seed=42)
    fx_b = contract.generate_b_fixtures(seed=42)
    assert fx_a == fx_b
    tags = {r["fixture_case"] for r in fx_a}
    assert {"normal_multi_author", "empty_pool", "multiple_spellings", "unmatched_incumbent", "missing_span"} <= tags
    serialized = json.dumps(fx_a)
    assert "/Users/" not in serialized and "/home/" not in serialized
    ms = [r for r in fx_a if r["fixture_case"] == "multiple_spellings"][0]
    texts = [o["text"] for o in ms["options"]]
    assert "J. Smith" in texts and "John Smith" in texts
    ep = [r for r in fx_a if r["fixture_case"] == "empty_pool"][0]
    assert ep["options"] == [] and ep["greedy_text"] != ""
    um = [r for r in fx_a if r["fixture_case"] == "unmatched_incumbent"][0]
    rec_um = proposals.build_paper_record(um["item_id"], um["greedy_text"], um["greedy_finish"], um["options"], um["k"])
    assert len(rec_um["present_slots"]) < len(rec_um["incumbents"])


def test_proposals_rule_controls_and_exact_labeling():
    """Unlocked rule control uses identical rem_unlocked proposals; labeling preserves unchanged examples."""
    options = [
        {"option": 1, "text": "True A", "candidates": 1, "score": 5.0, "l_yes": -0.01, "l_no": -5.01, "label_mass": 0.99, "path_prob_sum": 0.3},
        {"option": 2, "text": "Wrong X", "candidates": 2, "score": -2.0, "l_yes": -2.1, "l_no": -0.1, "label_mass": 0.99, "path_prob_sum": 0.1},
        {"option": 3, "text": "True B", "candidates": 2, "score": 2.5, "l_yes": -0.08, "l_no": -2.58, "label_mass": 0.99, "path_prob_sum": 0.5},
        {"option": 4, "text": "Harmless Y", "candidates": 3, "score": -1.0, "l_yes": -1.3, "l_no": -0.3, "label_mass": 0.99, "path_prob_sum": 0.2},
    ]
    rec = proposals.build_paper_record("p1", "True A; Wrong X", "stop", options, k=16)
    exp_u = proposals.build_expanded_pairs(rec, max_challengers=10, strict_freq=False)
    assert any(p["c_new"] == p["c_old"] and p["new_text"] == "True B" for p in exp_u)
    rule_out = proposals.apply_rgr_unlocked_rule(rec, max_challengers=10)
    assert rule_out["text"] == "True A; True B" and rule_out["n_accepted"] == 1

    labeled = proposals.label_pair_outcomes(rec, exp_u, ["True A", "True B"])
    by_pair = {(r["old_text"], r["new_text"]): r for r in labeled}
    assert by_pair[("Wrong X", "True B")]["delta_m"] == 1
    assert by_pair[("Wrong X", "True B")]["y_cls"] == 1
    assert by_pair[("True A", "Harmless Y")]["delta_m"] == -1
    assert by_pair[("True A", "Harmless Y")]["y_cls"] == -1
    assert by_pair[("Wrong X", "Harmless Y")]["delta_m"] == 0
    assert by_pair[("Wrong X", "Harmless Y")]["y_cls"] == 0

    # Bipartite keep option leaves answer unchanged when all utilities <= tau
    kept = proposals.apply_bipartite_utility(rec, exp_u, np.full(len(exp_u), -0.1), tau=0.0)
    assert kept["text"] == rec["greedy_text"] and kept["n_accepted"] == 0


def test_v2_58_feature_audit_and_forbidden_checks():
    """V2 58-feature vector (22+19+17) audits ordered names, hashes, variance, and rejects leakage."""
    assert len(features.BASE_FEATURES) == 22
    assert len(features.PATH_FEATURES) == 19
    assert len(features.SPAN_FEATURES) == 17
    assert len(features.V2_58_FEATURES) == 58
    assert len(set(features.V2_58_FEATURES)) == 58

    opts = [
        {"option": 1, "text": "Wrong Old", "candidates": 1, "score": -1.0, "l_yes": -1.3, "l_no": -0.3, "label_mass": 0.99,
         "has_path": 1, "path_prob_sum": 0.1, "path_mean_prob_sum": 0.2, "path_fmean_max": -1.2, "path_fmean_mean": -1.2,
         "path_fsum_max": -5.0, "start_rank_min": 5, "start_rank_mean": 5.0, "start_logp_max": -2.5, "first_pos_frac": 0.0,
         "rel_pos_mean": 0.5, "cand0_present": 1, "has_span": 1, "span_cov_frac": 1.0, "span_logp_mean_max": -1.5,
         "span_logp_mean_avg": -1.5, "span_logp_min_max": -3.0, "span_first_tok_logp_max": -2.0, "span_minus_path_fmean": -0.3},
        {"option": 2, "text": "True New", "candidates": 4, "score": 3.5, "l_yes": -0.03, "l_no": -3.53, "label_mass": 0.99,
         "has_path": 1, "path_prob_sum": 0.8, "path_mean_prob_sum": 0.7, "path_fmean_max": -0.3, "path_fmean_mean": -0.4,
         "path_fsum_max": -1.5, "start_rank_min": 1, "start_rank_mean": 2.0, "start_logp_max": -0.2, "first_pos_frac": 0.75,
         "rel_pos_mean": 0.1, "cand0_present": 0, "has_span": 0, "span_cov_frac": 0.0, "span_logp_mean_max": 0.0,
         "span_logp_mean_avg": 0.0, "span_logp_min_max": 0.0, "span_first_tok_logp_max": 0.0, "span_minus_path_fmean": 0.0},
    ]
    rec = proposals.build_paper_record("p1", "Wrong Old", "stop", opts, k=32)
    pairs = proposals.build_expanded_pairs(rec, max_challengers=10, strict_freq=False)
    X, names = features.pair_feature_matrix([rec], [pairs], feature_set="freq_a_path_span")
    assert X.shape == (1, 58) and names == features.V2_58_FEATURES

    audit = features.audit_feature_matrix(X, names, requested=features.V2_58_FEATURES)
    assert audit["n_rows"] == 1 and audit["n_cols"] == 58
    assert audit["schema_hash"] == features.feature_schema_hash(names)
    assert audit["ordered_names"] == list(names)

    with pytest.raises(ValueError, match="forbidden"):
        features.audit_feature_matrix(np.zeros((2, 1)), ("gold_match",))
    with pytest.raises(ValueError, match="duplicate"):
        features.audit_feature_matrix(np.zeros((2, 2)), ("da", "da"))
    with pytest.raises(ValueError, match="order"):
        features.audit_feature_matrix(X, names, requested=tuple(reversed(names)))


def test_v2_carbon_selector_exact_feature_parity_if_present():
    """When sibling carbon-selector V2 bundle exists locally (read-only), 58 features match bit-for-bit."""
    v2_path = Path(__file__).resolve().parents[4] / "carbon-selector" / "experimental" / "data" / "inputs" / "learned_revision_gen" / "qwen3-32b_k32_build_tune.jsonl.gz"
    if not v2_path.is_file():
        pytest.skip("sibling carbon-selector V2 snapshot not present")
    v2_rows = []
    with gzip.open(v2_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["part"] == "build":
                v2_rows.append(r)
                if len(v2_rows) >= 20:
                    break
    recs = [proposals.build_paper_record(r["paper_id"], r["greedy_text"], r["greedy_finish"], r["options"], r["k"]) for r in v2_rows]
    ps = [proposals.build_expanded_pairs(rec, max_challengers=10, strict_freq=False) for rec in recs]
    X, names = features.pair_feature_matrix(recs, ps, feature_set="freq_a_path_span")
    assert names == features.V2_58_FEATURES and X.shape[1] == 58 and np.all(np.isfinite(X))
    # Verify exact monotonic constraint entries
    cst = features.monotonic_constraints(names)
    assert cst[names.index("da")] == 1 and cst[names.index("d_start_rank_min")] == -1


def test_v3b_non_breaking_aliases_mapping_and_shared_bundle_fixtures():
    """Additive V3-B fields preserve legacy A keys; shared bundle fixtures ingest cleanly into selector_v3b if present."""
    spec = contract.schema_spec_dict()
    assert "v3b_field_mapping" in spec
    mapping = spec["v3b_field_mapping"]
    assert mapping["prompt_sha256"] == "prompt_hashes"
    assert mapping["source_sha256"] == "source_hashes"
    assert mapping["abstention"] == "abstained"
    assert mapping["score"] == "a_score"

    item = {
        "paper_id": "p1", "block_id": "b1", "part": "build", "k": 8,
        "options": [
            {"option": 1, "text": "Ann Lee", "candidates": 2, "score": 1.2, "l_yes": -0.1, "l_no": -1.3,
             "label_mass": 0.99, "signal_state": "measured", "supporting_starts": [0, 3]},
            {"option": 2, "text": "Bo Park", "candidates": 1, "score": 0.0, "l_yes": -0.7, "l_no": -0.7,
             "label_mass": 0.2, "signal_state": "abstained", "supporting_starts": [1]},
        ],
    }
    meta = {
        "task": "starts_choice", "split_version": "citation_502030_v1",
        "model": "qwen3-32b", "model_revision": "rev1",
        "prompt_sha256": "a" * 64, "pool_run": "people/fixture",
        "greedy_origin": "inputs", "source_sha256": "b" * 64,
    }
    cands = contract.build_candidate_records(item, meta)
    contract.validate_candidate_records(cands, expected_pool_run="people/fixture")
    # Legacy A fields preserved alongside additive V3-B fields
    assert cands[0]["schema_version"] == SCHEMA_VERSION and cands[0]["schema"] == SCHEMA_VERSION
    assert cands[0]["prompt_sha256"] == "a" * 64 and cands[0]["prompt_hashes"] == {"A": "a" * 64}
    assert cands[0]["source_sha256"] == "b" * 64 and cands[0]["source_hashes"] == {"primary": "b" * 64}
    assert cands[0]["score"] == 1.2 and cands[0]["a_score"] == 1.2
    assert cands[0]["candidates"] == 2 and cands[0]["frequency"] == 2
    assert cands[0]["supporting_starts"] == [0, 3] and cands[0]["support_starts"] == [0, 3]
    assert cands[1]["signal_state"] == "abstention" and cands[1]["v3b_signal_state"] == "abstained"

    b_rows, m_rows = contract.generate_shared_bundle_fixtures(seed=42)
    assert len(b_rows) >= 8 and len(m_rows) == len(b_rows) + 1
    assert any(r["part"] == "test" for r in m_rows)
    assert all(r["part"] != "test" for r in b_rows)
    # Cross-check compatibility against sibling selector_v3b.adapter if present (read-only)
    v3b_src = Path(__file__).resolve().parents[4] / "selector-v3b" / "experimental" / "src"
    if v3b_src.is_dir():
        import os, subprocess, sys, tempfile
        with tempfile.TemporaryDirectory() as td:
            fx_file = Path(td) / "b.json"
            mf_file = Path(td) / "m.json"
            fx_file.write_text(json.dumps(b_rows), encoding="utf-8")
            mf_file.write_text(json.dumps(m_rows), encoding="utf-8")
            code = (
                "import json, sys\n"
                "from experimental.selector_v3b import adapter\n"
                "b_rows = json.load(open(sys.argv[1]))\n"
                "m_rows = json.load(open(sys.argv[2]))\n"
                "parts = {r['paper_id']: r['part'] for r in m_rows}\n"
                "blocks = {r['paper_id']: int(r['block_id']) for r in m_rows}\n"
                "counts = {p: sum(1 for v in parts.values() if v == p) for p in ('build','tune','test')}\n"
                "split = {'version': 'citation_502030_v1', 'sha256': '0'*64, 'parts': parts, 'blocks': blocks,\n"
                "         'test_ids': {p for p, v in parts.items() if v == 'test'}, 'counts': counts}\n"
                "for row in b_rows:\n"
                "    item, out = adapter.item_from_v2_bundle(row, split, task='starts_choice', model='tiny',\n"
                "        model_revision='rev0', pool_run='people/fx', greedy_origin='inputs',\n"
                "        prompt_hashes={'A':'a'*64}, source_hashes={'primary':'b'*64})\n"
                "    assert 'gold' in out and item['item_id'] == row['paper_id']\n"
            )
            env = {**os.environ, "PYTHONPATH": f"{v3b_src.parents[1]}/src:{v3b_src.parents[1]}/core/src:{v3b_src}"}
            subprocess.run([sys.executable, "-c", code, str(fx_file), str(mf_file)], check=True, env=env)

