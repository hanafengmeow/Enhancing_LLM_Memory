"""Canonical selector_v3_1 schema, validators, join guard, V3-B field mapping, and synthetic fixtures."""

from __future__ import annotations

import math

from . import SCHEMA_VERSION

CANDIDATE_KEY_FIELDS = ("task", "split_version", "model", "model_revision", "k", "item_id", "candidate_id")
PAIR_KEY_FIELDS = CANDIDATE_KEY_FIELDS[:-1] + ("incumbent_slot", "candidate_id")
METADATA_FIELDS = ("block_id", "part", "prompt_sha256", "pool_run", "greedy_origin", "source_sha256")
REQUIRED_CANDIDATE_FIELDS = CANDIDATE_KEY_FIELDS + METADATA_FIELDS + (
    "text", "candidates", "score", "l_yes", "l_no", "label_mass", "signal_state", "supporting_starts",
)
REQUIRED_PAIR_FIELDS = PAIR_KEY_FIELDS + METADATA_FIELDS + (
    "incumbent_candidate_id", "incumbent_text", "candidate_text",
)
SIGNAL_STATES = ("measured", "abstention", "unavailable")
SIGNAL_STATE_ALIASES = {"abstained": "abstention"}
V3B_SIGNAL_NAME = {"measured": "measured", "abstention": "abstained", "unavailable": "unavailable"}
V3B_FIELD_MAPPING = {
    "schema_version": "schema",
    "prompt_sha256": "prompt_hashes",
    "source_sha256": "source_hashes",
    "abstention": "abstained",
    "score": "a_score",
    "l_yes": "a_l_yes",
    "l_no": "a_l_no",
    "label_mass": "a_label_mass",
    "candidates": "frequency",
    "supporting_starts": "support_starts",
}
FORBIDDEN_FEATURE_TOKENS = (
    "gold", "citation", "author", "block", "part", "paper_id", "group",
    "year", "field", "text_id", "qid", "item_id", "outcome", "win_rate",
)


def _norm_state(state: str) -> str:
    return SIGNAL_STATE_ALIASES.get(state, state)


def assert_no_future_starts(supporting_starts: list[int], k: int, ctx: str) -> None:
    """Reject any start index < 0 or >= k (future-prefix leakage)."""
    for cid in supporting_starts:
        if int(cid) < 0 or int(cid) >= int(k):
            raise ValueError(f"{ctx}: future start {cid} >= k={k}")


def validate_candidate_records(records: list[dict], expected_pool_run: str | None = None,
                               allowed_parts: tuple[str, ...] = ("build", "tune")) -> list[dict]:
    """Validate candidate records against selector_v3_1 (accepting V3-B 'abstained' alias)."""
    seen: set[tuple] = set()
    state_counts = {s: 0 for s in SIGNAL_STATES}
    for idx, r in enumerate(records):
        if "group" in r:
            raise ValueError(f"record[{idx}]: forbidden legacy group label on {r.get('item_id')}")
        missing = [f for f in REQUIRED_CANDIDATE_FIELDS if f not in r]
        if missing:
            raise ValueError(f"record[{idx}]: missing required fields {missing}")
        if r.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"record[{idx}]: schema_version {r.get('schema_version')!r} != {SCHEMA_VERSION!r}")
        if r["part"] == "test":
            raise ValueError(f"record[{idx}]: forbidden test-split item {r['item_id']}")
        if r["part"] not in allowed_parts:
            raise ValueError(f"record[{idx}]: invalid part {r['part']!r} on {r['item_id']}")
        if expected_pool_run is not None and r["pool_run"] != expected_pool_run:
            raise ValueError(f"record[{idx}]: pool_run {r['pool_run']!r} != expected {expected_pool_run!r}")
        key = tuple(r[f] for f in CANDIDATE_KEY_FIELDS)
        if key in seen:
            raise ValueError(f"record[{idx}]: duplicate candidate key {key}")
        seen.add(key)
        assert_no_future_starts(r["supporting_starts"], int(r["k"]), f"record[{idx}]")
        state = _norm_state(r["signal_state"])
        if state not in SIGNAL_STATES:
            raise ValueError(f"record[{idx}]: invalid signal_state {r['signal_state']!r}")
        state_counts[state] += 1
        for sf in ("score", "l_yes", "l_no", "label_mass"):
            v = r[sf]
            if state in ("measured", "abstention") and (v is None or not math.isfinite(float(v))):
                raise ValueError(f"record[{idx}]: non-finite {sf}={v!r} for state {state!r}")
            if state == "unavailable" and v is not None:
                raise ValueError(f"record[{idx}]: unavailable record must have {sf}=None, got {v!r}")
    return [{"n_records": len(records), **{f"state_{k}": v for k, v in state_counts.items()}}]


def validate_pair_records(records: list[dict], expected_pool_run: str | None = None) -> dict:
    """Validate keyed pair records for selector_v3_1 (zero duplicates, zero test, zero legacy group)."""
    seen: set[tuple] = set()
    for idx, r in enumerate(records):
        if "group" in r:
            raise ValueError(f"pair[{idx}]: forbidden legacy group label on {r.get('item_id')}")
        missing = [f for f in REQUIRED_PAIR_FIELDS if f not in r]
        if missing:
            raise ValueError(f"pair[{idx}]: missing required fields {missing}")
        if r.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"pair[{idx}]: schema_version {r.get('schema_version')!r} != {SCHEMA_VERSION!r}")
        if r["part"] == "test":
            raise ValueError(f"pair[{idx}]: forbidden test-split item {r['item_id']}")
        if int(r["incumbent_slot"]) < 0:
            raise ValueError(f"pair[{idx}]: incumbent_slot must be zero-based >= 0")
        if expected_pool_run is not None and r["pool_run"] != expected_pool_run:
            raise ValueError(f"pair[{idx}]: pool_run {r['pool_run']!r} != expected {expected_pool_run!r}")
        key = tuple(r[f] for f in PAIR_KEY_FIELDS)
        if key in seen:
            raise ValueError(f"pair[{idx}]: duplicate pair key {key}")
        seen.add(key)
    return {"n_pairs": len(records), "n_unique_keys": len(seen)}


def strict_left_join_pairs(left_pairs: list[dict], right_rows: list[dict],
                           require_all: bool = False) -> tuple[list[dict], dict]:
    """Left-join external signal rows onto canonical pairs; never silently inner-join or drop rows."""
    right_map: dict[tuple, dict] = {}
    for idx, rr in enumerate(right_rows):
        key = tuple(rr[f] for f in PAIR_KEY_FIELDS)
        if key in right_map:
            raise ValueError(f"right[{idx}]: duplicate join key {key}")
        right_map[key] = rr
    out, matched, unavailable = [], 0, 0
    for lp in left_pairs:
        key = tuple(lp[f] for f in PAIR_KEY_FIELDS)
        rr = right_map.get(key)
        if rr is None:
            if require_all:
                raise ValueError(f"silent inner join blocked: missing external row for pair key {key}")
            unavailable += 1
            out.append({**lp, "ext_signal_state": "unavailable"})
        else:
            if rr.get("candidate_text") is not None and rr["candidate_text"] != lp["candidate_text"]:
                raise ValueError(f"candidate_text mismatch on key {key}: {rr['candidate_text']!r} != {lp['candidate_text']!r}")
            if rr.get("incumbent_text") is not None and rr["incumbent_text"] != lp["incumbent_text"]:
                raise ValueError(f"incumbent_text mismatch on key {key}: {rr['incumbent_text']!r} != {lp['incumbent_text']!r}")
            matched += 1
            out.append({**lp, "ext_signal_state": rr.get("signal_state", "measured"), "ext_payload": rr})
    return out, {"input_pairs": len(left_pairs), "right_rows": len(right_rows), "matched": matched, "unavailable": unavailable}


def build_candidate_records(item: dict, meta: dict) -> list[dict]:
    """Project one paper-model-K view into selector_v3_1 candidate records with non-breaking V3-B companion keys."""
    p_hashes = dict(meta.get("prompt_hashes") or {"A": meta["prompt_sha256"]})
    s_hashes = dict(meta.get("source_hashes") or {"primary": meta["source_sha256"]})
    out = []
    for o in item["options"]:
        state = _norm_state(o.get("signal_state", "measured"))
        starts = list(o.get("supporting_starts", o.get("support_starts", [])))
        sc = None if state == "unavailable" else float(o["score"])
        ly = None if state == "unavailable" else float(o["l_yes"])
        ln = None if state == "unavailable" else float(o["l_no"])
        lm = None if state == "unavailable" else float(o["label_mass"])
        out.append({
            "schema_version": SCHEMA_VERSION, "schema": SCHEMA_VERSION,
            "task": meta["task"], "split_version": meta["split_version"],
            "model": meta["model"], "model_revision": meta["model_revision"],
            "k": int(item["k"]), "item_id": item["paper_id"], "candidate_id": int(o["option"]),
            "text": o["text"], "candidates": int(o["candidates"]), "frequency": int(o["candidates"]),
            "score": sc, "a_score": sc, "l_yes": ly, "a_l_yes": ly, "l_no": ln, "a_l_no": ln,
            "label_mass": lm, "a_label_mass": lm,
            "signal_state": state, "v3b_signal_state": V3B_SIGNAL_NAME[state],
            "supporting_starts": starts, "support_starts": starts,
            "block_id": item["block_id"], "part": item["part"],
            "prompt_sha256": meta["prompt_sha256"], "prompt_hashes": p_hashes,
            "pool_run": meta["pool_run"], "greedy_origin": meta["greedy_origin"],
            "source_sha256": meta["source_sha256"], "source_hashes": s_hashes,
        })
    return out


def build_pair_records(rec: dict, pairs: list[dict], meta: dict) -> list[dict]:
    """Project swap pairs into selector_v3_1 keyed pair records with non-breaking V3-B companion keys."""
    p_hashes = dict(meta.get("prompt_hashes") or {"A": meta["prompt_sha256"]})
    s_hashes = dict(meta.get("source_hashes") or {"primary": meta["source_sha256"]})
    return [{
        "schema_version": SCHEMA_VERSION, "schema": SCHEMA_VERSION,
        "task": meta["task"], "split_version": meta["split_version"],
        "model": meta["model"], "model_revision": meta["model_revision"],
        "k": int(rec["k"]), "item_id": rec["paper_id"],
        "incumbent_slot": int(p["slot"]), "candidate_id": int(p["new_opt"]),
        "incumbent_candidate_id": int(p["old_opt"]),
        "incumbent_text": p["old_text"], "candidate_text": p["new_text"],
        "block_id": meta["block_id"], "part": meta["part"],
        "prompt_sha256": meta["prompt_sha256"], "prompt_hashes": p_hashes,
        "pool_run": meta["pool_run"], "greedy_origin": meta["greedy_origin"],
        "source_sha256": meta["source_sha256"], "source_hashes": s_hashes,
    } for p in pairs]


def schema_spec_dict() -> dict:
    """Exportable JSON contract specification including explicit V3-A <-> V3-B field mapping."""
    return {
        "schema_version": SCHEMA_VERSION, "candidate_key_fields": list(CANDIDATE_KEY_FIELDS),
        "pair_key_fields": list(PAIR_KEY_FIELDS), "metadata_fields": list(METADATA_FIELDS),
        "required_candidate_fields": list(REQUIRED_CANDIDATE_FIELDS),
        "required_pair_fields": list(REQUIRED_PAIR_FIELDS),
        "signal_states": list(SIGNAL_STATES), "signal_state_aliases": dict(SIGNAL_STATE_ALIASES),
        "v3b_field_mapping": dict(V3B_FIELD_MAPPING),
        "forbidden_feature_tokens": list(FORBIDDEN_FEATURE_TOKENS),
        "rules": [
            "Zero-based incumbent slots in original Greedy output order.",
            "Original pool candidate_id and unchanged surface spelling (no identity merging).",
            "Reject duplicate keys, future starts (start >= k), wrong pool_run, non-finite scores, test rows, and legacy group keys.",
            "Never silently inner-join external signals; mark missing rows unavailable instead of zero or abstention.",
        ],
    }


def _opt(oid: int, text: str, starts: list[int], score: float, has_span: int = 1,
         fmean: float = -0.4, rank: int = 1, cand0: int = 0, state: str = "measured") -> dict:
    cands = len(starts)
    is_unavail = state == "unavailable"
    return {
        "option": oid, "text": text, "candidates": cands,
        "score": None if is_unavail else score, "l_yes": None if is_unavail else (-0.05 if score > 0 else -1.5),
        "l_no": None if is_unavail else ((-0.05 - score) if score > 0 else (-1.5 - score)),
        "label_mass": None if is_unavail else (0.2 if state in ("abstention", "abstained") else 0.99),
        "signal_state": state, "supporting_starts": list(starts), "support_starts": list(starts),
        "has_path": 1, "path_prob_sum": min(0.99, 0.1 * cands), "path_mean_prob_sum": min(0.99, 0.1 * cands),
        "path_fmean_max": fmean, "path_fmean_mean": fmean - 0.05, "path_fsum_max": fmean * 4.0,
        "start_rank_min": float(rank), "start_rank_mean": float(rank), "start_logp_max": fmean,
        "first_pos_frac": 0.5, "rel_pos_mean": 0.25, "cand0_present": cand0,
        "has_span": has_span, "span_cov_frac": float(has_span),
        "span_logp_mean_max": fmean if has_span else 0.0, "span_logp_mean_avg": fmean if has_span else 0.0,
        "span_logp_min_max": (fmean - 0.5) if has_span else 0.0,
        "span_first_tok_logp_max": (fmean - 0.1) if has_span else 0.0, "span_minus_path_fmean": 0.0,
    }


def generate_b_fixtures(seed: int = 42) -> list[dict]:
    """Deterministic synthetic fixture items covering required edge cases for V3-B."""
    _ = seed
    meta = {"schema_version": SCHEMA_VERSION, "task": "starts_choice", "split_version": "citation_502030_v1",
            "model": "qwen3-32b", "model_revision": "fixture-rev", "prompt_sha256": "0" * 64,
            "pool_run": "people/fixture-pool", "greedy_origin": "inputs", "source_sha256": "1" * 64}
    return [
        {**meta, "fixture_case": "normal_multi_author", "item_id": "fx_normal", "block_id": "fx_b1", "part": "build",
         "citation_bin": "129-256", "k": 8, "greedy_text": "Ann Lee; Wrong One", "greedy_finish": "stop",
         "gold_authors": ["Ann Lee", "Bo Park"],
         "options": [_opt(1, "Ann Lee", [0, 1, 2], 2.8, cand0=1), _opt(2, "Wrong One", [0], -1.2, rank=4, cand0=1),
                     _opt(3, "Bo Park", [1, 2, 3, 4], 3.1, rank=1)]},
        {**meta, "fixture_case": "empty_pool", "item_id": "fx_empty", "block_id": "fx_b2", "part": "build",
         "citation_bin": "0-2", "k": 8, "greedy_text": "Solo Ghost", "greedy_finish": "stop",
         "gold_authors": ["Real Author"], "options": []},
        {**meta, "fixture_case": "multiple_spellings", "item_id": "fx_spell", "block_id": "fx_b3", "part": "build",
         "citation_bin": "513-1024", "k": 8, "greedy_text": "J. Smith; Other Wrong", "greedy_finish": "stop",
         "gold_authors": ["John Smith", "Ada Lin"],
         "options": [_opt(1, "J. Smith", [0, 2], 1.5, cand0=1), _opt(2, "John Smith", [1, 3, 4], 2.9, rank=1),
                     _opt(3, "Other Wrong", [0], -1.8, rank=5, cand0=1), _opt(4, "Ada Lin", [2, 5], 2.2, rank=2)]},
        {**meta, "fixture_case": "unmatched_incumbent", "item_id": "fx_unmatched", "block_id": "fx_b4", "part": "tune",
         "citation_bin": "17-32", "k": 8, "greedy_text": "Unseen Name; Seen Wrong", "greedy_finish": "stop",
         "gold_authors": ["True Cand"],
         "options": [_opt(1, "Seen Wrong", [0], -1.0, cand0=1), _opt(2, "True Cand", [1, 2, 3], 2.4, rank=1)]},
        {**meta, "fixture_case": "missing_span", "item_id": "fx_nospan", "block_id": "fx_b5", "part": "tune",
         "citation_bin": "1025-2048", "k": 8, "greedy_text": "Preamble Name", "greedy_finish": "stop",
         "gold_authors": ["Clean Name"],
         "options": [_opt(1, "Preamble Name", [0], -0.5, has_span=0, fmean=-1.1, rank=3, cand0=1),
                     _opt(2, "Clean Name", [1, 2, 3, 4], 3.0, has_span=1, fmean=-0.3, rank=1)]},
    ]


def generate_shared_bundle_fixtures(seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Generate realistic V2-bundle-layout synthetic rows + split manifest shared across V3-A and V3-B."""
    _ = seed
    def _row(pid: str, part: str, blk: int, cbin: str, k: int, gtxt: str, gold: list[str], opts: list[dict]) -> dict:
        return {"paper_id": pid, "part": part, "citation_bin": cbin, "block_id": blk,
                "greedy_text": gtxt, "greedy_finish": "stop", "gold": {"authors": gold}, "k": k, "options": opts}
    rows = [
        _row("sh-basic", "build", 1, "129-256", 8, "Ann Lee; Bob Kay; Cy Poe", ["Ann Lee", "Dee Roe"],
             [_opt(1, "Ann Lee", [0, 1, 2, 4, 6], 1.5, cand0=1), _opt(2, "Bob Kay", [0], -2.0, cand0=1),
              _opt(3, "A. Lee", [3, 5, 7], 0.5), _opt(4, "Dee Roe", [1, 2, 3, 5], 2.5),
              _opt(5, "Eve Fox", [7], -1.0, has_span=0), _opt(6, "Fay Orr", [4, 6], 3.0)]),
        _row("sh-empty", "tune", 2, "0-2", 8, "Gus Hall", ["Hal Ives"], []),
        _row("sh-ties", "tune", 3, "513-1024", 16, "Ian Moss; Jo Park", ["Jo Park", "Lia Chen"],
             [_opt(1, "Ian Moss", [0, 9], 0.25, cand0=1), _opt(2, "Jo Park", [0, 3], -0.75, cand0=1),
              _opt(3, "Kai Lund", [1, 2], 0.25), _opt(4, "Lia Chen", [5, 12], 1.0), _opt(5, "Max Ito", [15], 4.0)]),
        _row("sh-none", "build", 4, "9-16", 8, "none", ["Ned Ash"],
             [_opt(1, "Ned Ash", [1, 2], 0.0), _opt(2, "Oli Roy", [3], 1.0)]),
        _row("sh-many", "build", 5, "1025-2048", 32, "Pat Orr", ["Rae C. Sun"],
             [_opt(1, "Pat Orr", [0], -0.5, cand0=1),
              *(_opt(n, f"Rae {chr(63 + n)}. Sun", list(range(n, n + 1 + n % 3)), 0.1 * n - 0.4) for n in range(2, 14))]),
        _row("sh-unmatched", "tune", 6, "17-32", 8, "Unseen One; Seen Bad", ["Good Cand"],
             [_opt(1, "Seen Bad", [0], -1.2, cand0=1), _opt(2, "Good Cand", [1, 2, 3], 2.2)]),
        _row("sh-nospan", "build", 7, "2049-4096", 8, "Pre Amble", ["Clean One"],
             [_opt(1, "Pre Amble", [0], -0.8, has_span=0, cand0=1), _opt(2, "Clean One", [1, 2, 3], 2.9)]),
        _row("sh-abstain", "tune", 8, "4097+", 8, "Ab Old", ["Ab New"],
             [_opt(1, "Ab Old", [0], 0.0, cand0=1, state="abstention"), _opt(2, "Ab New", [1, 2], 1.8)]),
    ]
    manifest = [{"paper_id": r["paper_id"], "block_id": r["block_id"], "citation_bin": r["citation_bin"], "part": r["part"]} for r in rows]
    manifest.append({"paper_id": "sh-test-excluded", "block_id": 99, "citation_bin": "0-2", "part": "test"})
    return rows, manifest
