"""A4-A6 9-cell catalog, empirical per-model semicolon verifier, read-only dry-run loader, and view pooling."""

from __future__ import annotations

from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from shared_core.authorship.questions.numbered import one_line

PROMPT_SHA_PAPER_A = "0a73a1ba2992414d8ba7371f88f64ba639c1f2d0a26b78ded7a931ac229da969"
PATH_DEFAULTS = {
    "has_path": 0, "path_prob_sum": 0.0, "path_mean_prob_sum": 0.0, "path_fmean_max": 0.0,
    "path_fmean_mean": 0.0, "path_fsum_max": 0.0, "start_rank_min": 0.0, "start_rank_mean": 0.0,
    "start_logp_max": 0.0, "first_pos_frac": 0.0, "rel_pos_mean": 1.0, "cand0_present": 0,
}
SPAN_DEFAULTS = {
    "has_span": 0, "span_cov_frac": 0.0, "span_logp_mean_max": 0.0, "span_logp_mean_avg": 0.0,
    "span_logp_min_max": 0.0, "span_first_tok_logp_max": 0.0, "span_minus_path_fmean": 0.0, "span_len": None,
}


def _cell(rev: str, pool: str, lists: str, rec: str, rsh: int, ans: str, ash: int, g_orig: str) -> dict:
    return {"model_revision": rev, "prompt_sha256": PROMPT_SHA_PAPER_A, "pool_run": f"people/{pool}",
            "lists_run": f"lists/{lists}", "rec_prefix": rec, "rec_shards": rsh, "answer_tag": ans,
            "answer_shards": ash, "greedy_origin": g_orig}


_Q32R, _Q32A = "9216db5781bf21249d130ec9da846c4624c16137", "2026-11-30_qwen3-32b_starts-all-v3"
_Q72R, _Q72A = "495f39366efef23836d0cfae4fbe635880d2be31", "2026-12-08_qwen2.5-72b_starts-all-v3"
_L70R, _L70A = "6f6073b423013f6a7d4d9f39144961bfbfbc386b", "2026-12-16_llama-3.3-70b_starts-all-v3"
_SPEC = (
    ("qwen3-32b", 8, _Q32R, "2026-12-09_qwen3-32b_starts-first8-v3c", "2026-12-01_qwen3-32b_starts-first8-v3", "2026-12-17_qwen3-32b_binary-k8-v1", 6, _Q32A, 40, "inputs"),
    ("qwen3-32b", 16, _Q32R, "2026-12-09_qwen3-32b_starts-first16-v3c", "2026-12-09_qwen3-32b_starts-first16-v3", "2026-12-17_qwen3-32b_binary-k16-v1", 10, _Q32A, 40, "inputs"),
    ("qwen3-32b", 32, _Q32R, "2026-12-09_qwen3-32b_starts-all-v3c", "2026-12-01_qwen3-32b_starts-all-v3", "2026-12-17_qwen3-32b_binary-k32-v1", 18, _Q32A, 40, "inputs"),
    ("qwen2.5-72b", 8, _Q72R, "2026-12-09_qwen2.5-72b_starts-first8-v3", "2026-12-09_qwen2.5-72b_starts-first8-v3", "2026-12-17_qwen2.5-72b_binary-k8-v1", 2, _Q72A, 32, "candidate_0"),
    ("qwen2.5-72b", 16, _Q72R, "2026-12-09_qwen2.5-72b_starts-first16-v3", "2026-12-09_qwen2.5-72b_starts-first16-v3", "2026-12-17_qwen2.5-72b_binary-k16-v1", 4, _Q72A, 32, "candidate_0"),
    ("qwen2.5-72b", 32, _Q72R, "2026-12-09_qwen2.5-72b_starts-all-v3", "2026-12-09_qwen2.5-72b_starts-all-v3", "2026-12-17_qwen2.5-72b_binary-k32-v1", 6, _Q72A, 32, "candidate_0"),
    ("llama-3.3-70b", 8, _L70R, "2026-12-16_llama-3.3-70b_starts-first8-v3", "2026-12-16_llama-3.3-70b_starts-first8-v3", "2026-12-17_llama-3.3-70b_binary-k8-v1", 3, _L70A, 32, "candidate_0"),
    ("llama-3.3-70b", 16, _L70R, "2026-12-16_llama-3.3-70b_starts-first16-v3", "2026-12-16_llama-3.3-70b_starts-first16-v3", "2026-12-17_llama-3.3-70b_binary-k16-v1", 4, _L70A, 32, "candidate_0"),
    ("llama-3.3-70b", 32, _L70R, "2026-12-16_llama-3.3-70b_starts-all-v3", "2026-12-16_llama-3.3-70b_starts-all-v3", "2026-12-17_llama-3.3-70b_binary-k32-v1", 8, _L70A, 32, "candidate_0"),
)
PAPER_SOURCE_CELLS: dict[tuple[str, int], dict] = {(m, k): _cell(*rest) for m, k, *rest in _SPEC}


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
        seen.add(pid); counts[part] += 1
        if part == "test":
            test_ids.add(pid)
        else:
            allowed[pid] = part
            meta[pid] = {"block_id": r.get("block_id"), "citation_bin": r.get("citation_bin")}
    return {"allowed": allowed, "test_ids": test_ids, "counts": counts, "meta": meta, "sha256": actual_sha}


def verify_semicolon_token_id(answer_rows: list[dict], model: str) -> dict:
    """Empirically detect and verify a model's semicolon token ID from its own answer token_ids."""
    hits: Counter[int] = Counter()
    checked = 0
    for r in answer_rows:
        txt, fin, tids = r.get("text") or "", r.get("finish_reason"), r.get("token_ids") or []
        if fin != "stop" or ";" not in txt or not tids:
            continue
        n_semi = len(txt.strip().split(";")) - 1
        if n_semi < 1:
            continue
        checked += 1
        cnts = Counter(int(t) for t in tids)
        for tid, cnt in cnts.items():
            if cnt != n_semi:
                continue
            segs, cur, ok = [], 0, True
            for t in tids:
                if int(t) == tid:
                    if cur == 0:
                        ok = False; break
                    segs.append(cur); cur = 0
                else:
                    cur += 1
            if ok and cur > 0 and len(segs) == n_semi:
                hits[tid] += 1
    if checked == 0 or not hits:
        return {"model": model, "semi_token_id": None, "verified": False,
                "n_checked_rows": checked, "n_agreed_rows": 0, "reason": "no_unambiguous_semicolon_token"}
    top_two = hits.most_common(2)
    best_tid, best_cnt = top_two[0]
    tied = len(top_two) > 1 and top_two[1][1] == best_cnt
    if tied or best_cnt < max(1, int(math.ceil(0.8 * checked))):
        return {"model": model, "semi_token_id": None, "verified": False,
                "n_checked_rows": checked, "n_agreed_rows": best_cnt, "reason": "ambiguous_or_low_agreement"}
    return {"model": model, "semi_token_id": int(best_tid), "verified": True,
            "n_checked_rows": checked, "n_agreed_rows": int(best_cnt), "reason": "ok"}


def extract_candidate_spans(text: str | None, finish_reason: str | None, kept_names: list[str],
                            token_ids: list[int] | None, token_logps: list[float] | None,
                            *, semi_token_id: int | None) -> dict[str, dict]:
    """Align semicolon-separated names using an explicit verified per-model semi_token_id (None -> missing)."""
    if semi_token_id is None or not text or not kept_names or not token_ids or not token_logps or len(token_logps) < len(token_ids):
        return {}
    raw_parts = [one_line(s) for s in text.strip().split(";")]
    norm_names = [one_line(n) for n in kept_names]
    n_kept = len(norm_names)
    if finish_reason == "stop":
        if len(raw_parts) != n_kept or raw_parts != norm_names:
            return {}
    elif len(raw_parts) < n_kept or raw_parts[:n_kept] != norm_names:
        return {}
    if token_ids.count(semi_token_id) != len(raw_parts) - 1:
        return {}
    lps = [float(x) for x in token_logps[:len(token_ids)]]
    spans, cur = [], []
    for tid, lp in zip(token_ids, lps):
        if int(tid) == int(semi_token_id):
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
    if not vals: return {}
    m = max(vals.values()); exps = {k: math.exp(v - m) for k, v in vals.items()}; s = sum(exps.values())
    return {k: v / s for k, v in exps.items()} if s > 0 else {k: 0.0 for k in exps}


def aggregate_option_signals(paper_id: str, options: list[dict], lists_candidates: list[dict],
                             answer_by_cand: dict[int, dict], k: int, *, semi_token_id: int | None,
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
            "norm_names": norm_names, "name_set": set(norm_names), "fsum": fsum_map[cid], "fmean": fmean_map[cid],
            "rank": int(start.get("rank", cid + 1)), "start_logp": float(start.get("logp", 0.0)),
            "spans": extract_candidate_spans(ans.get("text"), ans.get("finish_reason"), c["names"],
                                             ans.get("token_ids"), ans.get("token_logps"), semi_token_id=semi_token_id),
        }
    p_path, p_mean = _softmax_dict(fsum_map), _softmax_dict(fmean_map)
    enriched = []
    for opt in options:
        text = opt["text"]
        supp = [cid for cid, info in cand_info.items() if text in info["name_set"]]
        if len(supp) != int(opt["candidates"]):
            raise ValueError(f"paper {paper_id} opt {opt['option']} ({text!r}): support {len(supp)} != {opt['candidates']}")
        if not supp:
            enriched.append({**opt, **PATH_DEFAULTS, **SPAN_DEFAULTS, "supporting_starts": [], "support_starts": [],
                             "signal_state": opt.get("signal_state", "unavailable" if opt.get("score") is None else "measured")})
            continue
        fmeans, ranks = [cand_info[c]["fmean"] for c in supp], [cand_info[c]["rank"] for c in supp]
        pos_list = [cand_info[c]["norm_names"].index(text) for c in supp]
        sp_hits = [cand_info[c]["spans"][text] for c in supp if text in cand_info[c]["spans"]]
        fmean_max = float(max(fmeans))
        span_f = ({"has_span": 1, "span_cov_frac": len(sp_hits) / len(supp),
                   "span_logp_mean_max": float(max(s["span_mean"] for s in sp_hits)),
                   "span_logp_mean_avg": float(np.mean([s["span_mean"] for s in sp_hits])),
                   "span_logp_min_max": float(max(s["span_min"] for s in sp_hits)),
                   "span_first_tok_logp_max": float(max(s["span_first"] for s in sp_hits)),
                   "span_minus_path_fmean": float(max(s["span_mean"] for s in sp_hits)) - fmean_max,
                   "span_len": float(np.mean([s["span_len"] for s in sp_hits]))}
                  if sp_hits else dict(SPAN_DEFAULTS))
        s_supp = sorted(supp)
        st = opt.get("signal_state", "unavailable" if opt.get("score") is None else "measured")
        enriched.append({
            **opt, "supporting_starts": s_supp, "support_starts": list(s_supp), "signal_state": st, "has_path": 1,
            "path_prob_sum": float(sum(p_path[c] for c in supp)),
            "path_mean_prob_sum": float(sum(p_mean[c] for c in supp)),
            "path_fmean_max": fmean_max, "path_fmean_mean": float(np.mean(fmeans)),
            "path_fsum_max": float(max(cand_info[c]["fsum"] for c in supp)),
            "start_rank_min": float(min(ranks)), "start_rank_mean": float(np.mean(ranks)),
            "start_logp_max": float(max(cand_info[c]["start_logp"] for c in supp)),
            "first_pos_frac": sum(1 for p in pos_list if p == 0) / len(pos_list),
            "rel_pos_mean": float(np.mean([p / max(1, len(cand_info[c]["norm_names"]) - 1) for c, p in zip(supp, pos_list)])),
            "cand0_present": int(0 in supp), **span_f,
        })
    return enriched


def _load_jsonl_gz(path: Path, wanted: set[str], id_key: str = "paper_id") -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh: return [r for r in (json.loads(line) for line in fh) if r[id_key] in wanted]

def _check_card(card_path: Path, expected: dict | None = None) -> dict:
    if not card_path.is_file(): raise FileNotFoundError(f"missing run card: {card_path.name}")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    if card.get("status") != "complete": raise ValueError(f"{card_path.parent.name}: status={card.get('status')!r} != 'complete'")
    st = card.get("settings") or {}
    for key, val in (expected or {}).items():
        if st.get(key) != val: raise ValueError(f"{card_path.parent.name}: {key}={st.get(key)!r} != expected {val!r}")
    return card

def _check_cards(runs_dir: Path, cell: dict) -> None:
    _check_card(runs_dir / cell["lists_run"] / "run.json"); _check_card(runs_dir / cell["pool_run"] / "run.json")
    for s in range(1, cell["answer_shards"] + 1):
        _check_card(runs_dir / "answer" / f"{cell['answer_tag']}-s{s}of{cell['answer_shards']}" / "run.json", {"model_revision": cell["model_revision"]})
    for s in range(1, cell["rec_shards"] + 1):
        _check_card(runs_dir / "recognize" / f"{cell['rec_prefix']}-s{s}of{cell['rec_shards']}" / "run.json",
                    {"prompt_sha256": cell["prompt_sha256"], "pool_run": cell["pool_run"], "lists_run": cell["lists_run"], "model_revision": cell["model_revision"]})

def _load_allowed_subset(inputs_dir: Path, man: dict, parts: tuple[str, ...], max_papers: int) -> tuple[dict, int]:
    papers, skipped_test = {}, 0
    for fn in ("papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"):
        pf = inputs_dir / fn
        if not pf.is_file(): continue
        with pf.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line); pid = r["paper_id"]
                if pid in man["test_ids"]: skipped_test += 1; continue
                if man["allowed"].get(pid) in parts and len(papers) < max_papers:
                    m = man["meta"][pid]
                    if str(r["block_id"]) != str(m["block_id"]) or str(r["citation_bin"]) != str(m["citation_bin"]):
                        raise ValueError(f"{pid}: block/citation mismatch against split manifest")
                    papers[pid] = {**r, "part": man["allowed"][pid]}
    return papers, skipped_test

def dry_run_paper_cell(source_data: str | Path, split_manifest: str | Path, model: str, k: int, *,
                       expected_manifest_sha256: str | None = None, parts: tuple[str, ...] = ("build",), max_papers: int = 5) -> dict:
    """Strictly read-only loader & integrity verifier for one Paper A cell (no training, no test, no writes)."""
    if any(pt == "test" for pt in parts): raise ValueError("dry_run_paper_cell refuses test split")
    cell, src = PAPER_SOURCE_CELLS[(model, int(k))], Path(source_data)
    man = load_split_manifest(split_manifest, expected_manifest_sha256)
    runs_dir = src / "runs"; _check_cards(runs_dir, cell)
    papers, skipped_test = _load_allowed_subset(src / "inputs", man, parts, max_papers)
    wanted = set(papers)
    ans_by_pid, ans_samples = {p: {} for p in wanted}, []
    for s in range(1, cell["answer_shards"] + 1):
        for r in _load_jsonl_gz(runs_dir / "answer" / f"{cell['answer_tag']}-s{s}of{cell['answer_shards']}" / "candidates.jsonl.gz", wanted):
            if int(r["candidate"]) < int(k):
                ans_by_pid[r["paper_id"]][int(r["candidate"])] = r; ans_samples.append(r)
    semi = verify_semicolon_token_id(ans_samples, model=model)
    lists_by_pid, opts_by_pid, rec_by_pid = {p: [] for p in wanted}, {p: [] for p in wanted}, {p: {} for p in wanted}
    for r in _load_jsonl_gz(runs_dir / cell["lists_run"] / "candidates.jsonl.gz", wanted): lists_by_pid[r["paper_id"]].append(r)
    for r in _load_jsonl_gz(runs_dir / cell["pool_run"] / "options.jsonl.gz", wanted): opts_by_pid[r["paper_id"]].append(r)
    for s in range(1, cell["rec_shards"] + 1):
        for r in _load_jsonl_gz(runs_dir / "recognize" / f"{cell['rec_prefix']}-s{s}of{cell['rec_shards']}" / "binary.jsonl.gz", wanted):
            rec_by_pid[r["paper_id"]][int(r["candidate_id"])] = r
    n_opts = n_span = 0
    for pid in sorted(wanted):
        po, pr = sorted(opts_by_pid[pid], key=lambda o: o["option"]), rec_by_pid[pid]
        if len(po) != len(pr): raise ValueError(f"{pid}: pool options {len(po)} != recognize {len(pr)}")
        base = []
        for o in po:
            sr = pr[int(o["option"])]
            if sr["text"] != o["text"]: raise ValueError(f"{pid} opt {o['option']}: text mismatch {o['text']!r} != {sr['text']!r}")
            base.append({"option": int(o["option"]), "text": o["text"], "candidates": int(o["candidates"]),
                         "score": float(sr["score"]), "l_yes": float(sr["l_yes"]), "l_no": float(sr["l_no"]), "label_mass": float(sr["label_mass"])})
        enr = aggregate_option_signals(pid, base, lists_by_pid[pid], ans_by_pid[pid], int(k), semi_token_id=semi["semi_token_id"])
        n_opts += len(enr); n_span += sum(int(o["has_span"]) for o in enr)
    return {"status": "PASS", "model": model, "k": int(k), "manifest_sha256": man["sha256"],
            "n_papers_checked": len(wanted), "test_rows_skipped": skipped_test, "greedy_origin": cell["greedy_origin"],
            "pool_run": cell["pool_run"], "lists_run": cell["lists_run"], "rec_prefix": cell["rec_prefix"],
            "n_options": n_opts, "n_span_aligned": n_span, "semicolon_check": semi}


def select_pool_views(view_rows: list[dict], mode: str, holdout_model: str | None = None) -> list[dict]:
    """Select A4 (Qwen3 K8/16/32), A5 (3 models K32), or A6 (all 9 cells), optionally holding out a target model."""
    if mode == "A4_qwen3_k": sel = [r for r in view_rows if r["model"] == "qwen3-32b" and int(r["k"]) in (8, 16, 32)]
    elif mode == "A5_models_k32": sel = [r for r in view_rows if int(r["k"]) == 32 and r["model"] in ("qwen3-32b", "qwen2.5-72b", "llama-3.3-70b")]
    elif mode == "A6_all9": sel = [r for r in view_rows if (r["model"], int(r["k"])) in PAPER_SOURCE_CELLS]
    else: raise ValueError(f"unknown pooling mode {mode!r}")
    return [r for r in sel if r["model"] != holdout_model] if holdout_model is not None else sel
