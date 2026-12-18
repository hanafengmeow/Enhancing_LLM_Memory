"""A4-A6 9-cell Paper source catalog, span extraction, future-start guards, and view pooling."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from shared_core.authorship.questions.numbered import one_line

SEMI_TOKEN_ID = 26
PROMPT_SHA_PAPER_A = "0a73a1ba2992414d8ba7371f88f64ba639c1f2d0a26b78ded7a931ac229da969"

PATH_DEFAULTS = {
    "has_path": 0, "path_prob_sum": 0.0, "path_mean_prob_sum": 0.0,
    "path_fmean_max": 0.0, "path_fmean_mean": 0.0, "path_fsum_max": 0.0,
    "start_rank_min": 0.0, "start_rank_mean": 0.0, "start_logp_max": 0.0,
    "first_pos_frac": 0.0, "rel_pos_mean": 1.0, "cand0_present": 0,
}
SPAN_DEFAULTS = {
    "has_span": 0, "span_cov_frac": 0.0, "span_logp_mean_max": 0.0,
    "span_logp_mean_avg": 0.0, "span_logp_min_max": 0.0,
    "span_first_tok_logp_max": 0.0, "span_minus_path_fmean": 0.0,
}

PAPER_SOURCE_CELLS: dict[tuple[str, int], dict] = {
    ("qwen3-32b", 8): {
        "model_revision": "9216db5781bf21249d130ec9da846c4624c16137", "prompt_sha256": PROMPT_SHA_PAPER_A,
        "pool_run": "people/2026-12-09_qwen3-32b_starts-first8-v3c", "lists_run": "lists/2026-12-01_qwen3-32b_starts-first8-v3",
        "rec_prefix": "2026-12-17_qwen3-32b_binary-k8-v1", "rec_shards": 6,
        "answer_tag": "2026-11-30_qwen3-32b_starts-all-v3", "answer_shards": 40, "greedy_origin": "inputs",
    },
    ("qwen3-32b", 16): {
        "model_revision": "9216db5781bf21249d130ec9da846c4624c16137", "prompt_sha256": PROMPT_SHA_PAPER_A,
        "pool_run": "people/2026-12-09_qwen3-32b_starts-first16-v3c", "lists_run": "lists/2026-12-09_qwen3-32b_starts-first16-v3",
        "rec_prefix": "2026-12-17_qwen3-32b_binary-k16-v1", "rec_shards": 10,
        "answer_tag": "2026-11-30_qwen3-32b_starts-all-v3", "answer_shards": 40, "greedy_origin": "inputs",
    },
    ("qwen3-32b", 32): {
        "model_revision": "9216db5781bf21249d130ec9da846c4624c16137", "prompt_sha256": PROMPT_SHA_PAPER_A,
        "pool_run": "people/2026-12-09_qwen3-32b_starts-all-v3c", "lists_run": "lists/2026-12-01_qwen3-32b_starts-all-v3",
        "rec_prefix": "2026-12-17_qwen3-32b_binary-k32-v1", "rec_shards": 18,
        "answer_tag": "2026-11-30_qwen3-32b_starts-all-v3", "answer_shards": 40, "greedy_origin": "inputs",
    },
    ("qwen2.5-72b", 8): {
        "model_revision": "495f39366efef23836d0cfae4fbe635880d2be31", "prompt_sha256": PROMPT_SHA_PAPER_A,
        "pool_run": "people/2026-12-09_qwen2.5-72b_starts-first8-v3", "lists_run": "lists/2026-12-09_qwen2.5-72b_starts-first8-v3",
        "rec_prefix": "2026-12-17_qwen2.5-72b_binary-k8-v1", "rec_shards": 2,
        "answer_tag": "2026-12-08_qwen2.5-72b_starts-all-v3", "answer_shards": 32, "greedy_origin": "candidate_0",
    },
    ("qwen2.5-72b", 16): {
        "model_revision": "495f39366efef23836d0cfae4fbe635880d2be31", "prompt_sha256": PROMPT_SHA_PAPER_A,
        "pool_run": "people/2026-12-09_qwen2.5-72b_starts-first16-v3", "lists_run": "lists/2026-12-09_qwen2.5-72b_starts-first16-v3",
        "rec_prefix": "2026-12-17_qwen2.5-72b_binary-k16-v1", "rec_shards": 4,
        "answer_tag": "2026-12-08_qwen2.5-72b_starts-all-v3", "answer_shards": 32, "greedy_origin": "candidate_0",
    },
    ("qwen2.5-72b", 32): {
        "model_revision": "495f39366efef23836d0cfae4fbe635880d2be31", "prompt_sha256": PROMPT_SHA_PAPER_A,
        "pool_run": "people/2026-12-09_qwen2.5-72b_starts-all-v3", "lists_run": "lists/2026-12-09_qwen2.5-72b_starts-all-v3",
        "rec_prefix": "2026-12-17_qwen2.5-72b_binary-k32-v1", "rec_shards": 6,
        "answer_tag": "2026-12-08_qwen2.5-72b_starts-all-v3", "answer_shards": 32, "greedy_origin": "candidate_0",
    },
    ("llama-3.3-70b", 8): {
        "model_revision": "6f6073b423013f6a7d4d9f39144961bfbfbc386b", "prompt_sha256": PROMPT_SHA_PAPER_A,
        "pool_run": "people/2026-12-16_llama-3.3-70b_starts-first8-v3", "lists_run": "lists/2026-12-16_llama-3.3-70b_starts-first8-v3",
        "rec_prefix": "2026-12-17_llama-3.3-70b_binary-k8-v1", "rec_shards": 3,
        "answer_tag": "2026-12-16_llama-3.3-70b_starts-all-v3", "answer_shards": 32, "greedy_origin": "candidate_0",
    },
    ("llama-3.3-70b", 16): {
        "model_revision": "6f6073b423013f6a7d4d9f39144961bfbfbc386b", "prompt_sha256": PROMPT_SHA_PAPER_A,
        "pool_run": "people/2026-12-16_llama-3.3-70b_starts-first16-v3", "lists_run": "lists/2026-12-16_llama-3.3-70b_starts-first16-v3",
        "rec_prefix": "2026-12-17_llama-3.3-70b_binary-k16-v1", "rec_shards": 4,
        "answer_tag": "2026-12-16_llama-3.3-70b_starts-all-v3", "answer_shards": 32, "greedy_origin": "candidate_0",
    },
    ("llama-3.3-70b", 32): {
        "model_revision": "6f6073b423013f6a7d4d9f39144961bfbfbc386b", "prompt_sha256": PROMPT_SHA_PAPER_A,
        "pool_run": "people/2026-12-16_llama-3.3-70b_starts-all-v3", "lists_run": "lists/2026-12-16_llama-3.3-70b_starts-all-v3",
        "rec_prefix": "2026-12-17_llama-3.3-70b_binary-k32-v1", "rec_shards": 8,
        "answer_tag": "2026-12-16_llama-3.3-70b_starts-all-v3", "answer_shards": 32, "greedy_origin": "candidate_0",
    },
}


def load_split_manifest(manifest_path: str | Path, expected_sha256: str | None = None) -> dict:
    """Load canonical split manifest separating build/tune from forbidden test IDs."""
    p = Path(manifest_path)
    actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(f"manifest sha256 {actual_sha} != expected {expected_sha256}")
    with p.open(encoding="utf-8") as fh:
        raw = list(csv.DictReader(fh))
    allowed, test_ids, meta, counts, seen = {}, set(), {}, {"build": 0, "tune": 0, "test": 0}, set()
    for r in raw:
        pid, part = r["paper_id"], r["part"]
        if pid in seen:
            raise ValueError(f"duplicate paper_id {pid}")
        seen.add(pid)
        counts[part] += 1
        if part == "test":
            test_ids.add(pid)
        else:
            allowed[pid] = part
            meta[pid] = {"block_id": r.get("block_id"), "citation_bin": r.get("citation_bin")}
    return {"allowed": allowed, "test_ids": test_ids, "counts": counts, "meta": meta, "sha256": actual_sha}


def extract_candidate_spans(text: str | None, finish_reason: str | None, kept_names: list[str],
                            token_ids: list[int] | None, token_logps: list[float] | None) -> dict[str, dict]:
    """Align semicolon-separated names to token_logps[:len(token_ids)] when unambiguous; else return {}."""
    if not text or not kept_names or not token_ids or not token_logps or len(token_logps) < len(token_ids):
        return {}
    raw_parts = [one_line(s) for s in text.strip().split(";")]
    norm_names = [one_line(n) for n in kept_names]
    n_kept = len(norm_names)
    if finish_reason == "stop":
        if len(raw_parts) != n_kept or raw_parts != norm_names:
            return {}
    elif len(raw_parts) < n_kept or raw_parts[:n_kept] != norm_names:
        return {}
    if token_ids.count(SEMI_TOKEN_ID) != len(raw_parts) - 1:
        return {}
    lps = [float(x) for x in token_logps[:len(token_ids)]]
    spans, cur = [], []
    for tid, lp in zip(token_ids, lps):
        if tid == SEMI_TOKEN_ID:
            spans.append(cur); cur = []
        else:
            cur.append(lp)
    spans.append(cur)
    if len(spans) != len(raw_parts) or any(len(spans[i]) == 0 for i in range(n_kept)):
        return {}
    out = {}
    for name, seg in zip(norm_names, spans[:n_kept]):
        if name not in out:
            out[name] = {"span_mean": float(sum(seg) / len(seg)), "span_min": float(min(seg)),
                         "span_first": float(seg[0]), "span_len": len(seg)}
    return out


def _softmax_dict(vals: dict[int, float]) -> dict[int, float]:
    if not vals:
        return {}
    m = max(vals.values())
    exps = {k: math.exp(v - m) for k, v in vals.items()}
    s = sum(exps.values())
    return {k: v / s for k, v in exps.items()} if s > 0 else {k: 0.0 for k in exps}


def aggregate_option_signals(paper_id: str, options: list[dict], lists_candidates: list[dict],
                             answer_by_cand: dict[int, dict], k: int,
                             reject_future_in_lists: bool = False) -> list[dict]:
    """Attach exact path and span generation signals to every option while blocking future starts >= k."""
    if reject_future_in_lists:
        for c in lists_candidates:
            if int(c["candidate"]) >= int(k):
                raise ValueError(f"paper {paper_id}: future start {c['candidate']} >= k={k}")
    kept = [c for c in lists_candidates if c.get("option") is not None and int(c["candidate"]) < int(k)]
    fsum_map, fmean_map, cand_info = {}, {}, {}
    for c in kept:
        cid = int(c["candidate"])
        ans = answer_by_cand.get(cid)
        if ans is None:
            raise ValueError(f"paper {paper_id}: missing answer row for kept candidate {cid}")
        norm_names = list(dict.fromkeys(one_line(n) for n in c["names"]))
        fsum_map[cid], fmean_map[cid] = float(ans["forward_sum"]), float(ans["forward_mean"])
        start = ans.get("start") or {}
        cand_info[cid] = {
            "norm_names": norm_names, "name_set": set(norm_names),
            "fsum": fsum_map[cid], "fmean": fmean_map[cid],
            "rank": int(start.get("rank", cid + 1)), "start_logp": float(start.get("logp", 0.0)),
            "spans": extract_candidate_spans(ans.get("text"), ans.get("finish_reason"), c["names"],
                                             ans.get("token_ids"), ans.get("token_logps")),
        }
    p_path, p_mean = _softmax_dict(fsum_map), _softmax_dict(fmean_map)
    enriched = []
    for opt in options:
        text = opt["text"]
        supp = [cid for cid, info in cand_info.items() if text in info["name_set"]]
        if len(supp) != int(opt["candidates"]):
            raise ValueError(f"paper {paper_id} opt {opt['option']} ({text!r}): support {len(supp)} != {opt['candidates']}")
        if not supp:
            enriched.append({**opt, **PATH_DEFAULTS, **SPAN_DEFAULTS, "supporting_starts": []})
            continue
        fmeans = [cand_info[c]["fmean"] for c in supp]
        fsums = [cand_info[c]["fsum"] for c in supp]
        ranks = [cand_info[c]["rank"] for c in supp]
        s_logps = [cand_info[c]["start_logp"] for c in supp]
        pos_list = [cand_info[c]["norm_names"].index(text) for c in supp]
        rel_list = [p / max(1, len(cand_info[c]["norm_names"]) - 1) for c, p in zip(supp, pos_list)]
        sp_hits = [cand_info[c]["spans"][text] for c in supp if text in cand_info[c]["spans"]]
        fmean_max = float(max(fmeans))
        if sp_hits:
            sp_max = float(max(s["span_mean"] for s in sp_hits))
            span_f = {"has_span": 1, "span_cov_frac": len(sp_hits) / len(supp), "span_logp_mean_max": sp_max,
                      "span_logp_mean_avg": float(np.mean([s["span_mean"] for s in sp_hits])),
                      "span_logp_min_max": float(max(s["span_min"] for s in sp_hits)),
                      "span_first_tok_logp_max": float(max(s["span_first"] for s in sp_hits)),
                      "span_minus_path_fmean": sp_max - fmean_max}
        else:
            span_f = dict(SPAN_DEFAULTS)
        enriched.append({
            **opt, "supporting_starts": sorted(supp), "has_path": 1,
            "path_prob_sum": float(sum(p_path[c] for c in supp)),
            "path_mean_prob_sum": float(sum(p_mean[c] for c in supp)),
            "path_fmean_max": fmean_max, "path_fmean_mean": float(np.mean(fmeans)),
            "path_fsum_max": float(max(fsums)), "start_rank_min": float(min(ranks)),
            "start_rank_mean": float(np.mean(ranks)), "start_logp_max": float(max(s_logps)),
            "first_pos_frac": sum(1 for p in pos_list if p == 0) / len(pos_list),
            "rel_pos_mean": float(np.mean(rel_list)), "cand0_present": int(0 in supp), **span_f,
        })
    return enriched


def select_pool_views(view_rows: list[dict], mode: str, holdout_model: str | None = None) -> list[dict]:
    """Select A4 (Qwen3 K8/16/32), A5 (3 models K32), or A6 (all 9 cells), optionally holding out a target model."""
    if mode == "A4_qwen3_k":
        sel = [r for r in view_rows if r["model"] == "qwen3-32b" and int(r["k"]) in (8, 16, 32)]
    elif mode == "A5_models_k32":
        sel = [r for r in view_rows if int(r["k"]) == 32 and r["model"] in ("qwen3-32b", "qwen2.5-72b", "llama-3.3-70b")]
    elif mode == "A6_all9":
        sel = [r for r in view_rows if (r["model"], int(r["k"])) in PAPER_SOURCE_CELLS]
    else:
        raise ValueError(f"unknown pooling mode {mode!r}")
    if holdout_model is not None:
        sel = [r for r in sel if r["model"] != holdout_model]
    return sel
