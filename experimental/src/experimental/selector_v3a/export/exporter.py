"""Streaming atomic exporter for Paper build+tune views_v1 (zero test access, zero raw data in git)."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

from shared_core.common.files import write_text_atomic

from .. import SCHEMA_VERSION, contract, proposals, views
from . import verify

CANONICAL_SPLIT_VERSION, CANONICAL_SPLIT_SHA256 = "citation_502030_v1", "187d365e11ea314e66eded05fff4172027c092a8351bb1dffd7477d511064d4b"
PRIORITY_3_CELLS: tuple[tuple[str, int], ...] = (("qwen2.5-72b", 8), ("qwen2.5-72b", 16), ("llama-3.3-70b", 8))
REMAINING_6_CELLS: tuple[tuple[str, int], ...] = (
    ("qwen3-32b", 8), ("qwen3-32b", 16), ("qwen3-32b", 32), ("qwen2.5-72b", 32), ("llama-3.3-70b", 16), ("llama-3.3-70b", 32),
)
ALL_9_CELLS: tuple[tuple[str, int], ...] = PRIORITY_3_CELLS + REMAINING_6_CELLS
PATH_EXTRA = ("has_path", "path_prob_sum", "path_mean_prob_sum", "path_fmean_max", "path_fmean_mean", "path_fsum_max",
              "start_rank_min", "start_rank_mean", "start_logp_max", "first_pos_frac", "rel_pos_mean", "cand0_present")
SPAN_EXTRA = ("has_span", "span_cov_frac", "span_logp_mean_max", "span_logp_mean_avg", "span_logp_min_max",
              "span_first_tok_logp_max", "span_minus_path_fmean", "span_len")
EXPORT_FILES = ("items_enriched.jsonl.gz", "gold_and_meta.jsonl.gz", "candidates.jsonl.gz", "pairs.jsonl.gz")
KEEP_COLS = ("candidate", "text", "finish_reason", "forward_sum", "forward_mean", "start", "token_ids", "token_logps")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _aggregate_sha256(mapping: dict[str, str]) -> str:
    payload = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_all_allowed_papers(inputs_dir: Path, man: dict) -> tuple[dict[str, dict], int]:
    """Filter all legacy papers_*_v3.jsonl strictly by new manifest IDs first; never retain test rows."""
    allowed, test_ids, meta = man["allowed"], man["test_ids"], man["meta"]
    papers: dict[str, dict] = {}
    skipped_test = 0
    for fn in ("papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"):
        pf = inputs_dir / fn
        if not pf.is_file():
            continue
        with pf.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                pid = r["paper_id"]
                if pid in test_ids:
                    skipped_test += 1
                    continue
                part = allowed.get(pid)
                if part is None:
                    continue
                if pid in papers:
                    raise ValueError(f"duplicate allowed paper_id {pid} across input files")
                m = meta[pid]
                if str(r["block_id"]) != str(m["block_id"]) or str(r["citation_bin"]) != str(m["citation_bin"]):
                    raise ValueError(f"{pid}: block/citation mismatch against split manifest")
                papers[pid] = {
                    "paper_id": pid,
                    "part": part,
                    "block_id": int(r["block_id"]),
                    "citation_bin": str(r["citation_bin"]),
                    "greedy_text": r.get("greedy_text") or "",
                    "greedy_finish": r.get("greedy_finish") or "stop",
                    "gold_authors": list((r.get("gold") or {}).get("authors", [])),
                }
    if set(papers) != set(allowed):
        missing = sorted(set(allowed) - set(papers))
        raise ValueError(f"missing {len(missing)} manifest allowed papers in {inputs_dir.name}, first {missing[:3]}")
    b_blks = {p["block_id"] for p in papers.values() if p["part"] == "build"}
    t_blks = {p["block_id"] for p in papers.values() if p["part"] == "tune"}
    if b_blks & t_blks:
        raise ValueError(f"build/tune block overlap detected: {len(b_blks & t_blks)} blocks")
    return papers, skipped_test


def _hash_and_load_sources(runs_dir: Path, cell: dict, wanted: set[str], k: int):
    """Verify upstream cards, hash every source file, and load lists, people, and recognize rows for allowed IDs."""
    source_hashes: dict[str, str] = {}

    def _rec_hash(rel: str) -> Path:
        p = runs_dir / rel
        if not p.is_file(): raise FileNotFoundError(f"missing source file {rel}")
        source_hashes[f"starts_choice/data/runs/{rel}"] = sha256_file(p)
        return p

    lists_p = _rec_hash(f"{cell['lists_run']}/candidates.jsonl.gz")
    lists_by_pid: dict[str, list[dict]] = {pid: [] for pid in wanted}
    with gzip.open(lists_p, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            pid = r["paper_id"]
            if pid in lists_by_pid and int(r["candidate"]) < k:
                lists_by_pid[pid].append({"candidate": int(r["candidate"]), "option": r["option"], "names": r["names"]})

    pool_p = _rec_hash(f"{cell['pool_run']}/options.jsonl.gz")
    opts_by_pid: dict[str, list[dict]] = {pid: [] for pid in wanted}
    seen_opts: set[tuple[str, int]] = set()
    with gzip.open(pool_p, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            pid = r["paper_id"]
            if pid in opts_by_pid:
                key = (pid, int(r["option"]))
                if key in seen_opts:
                    raise ValueError(f"duplicate pool option {key}")
                seen_opts.add(key)
                opts_by_pid[pid].append({"option": int(r["option"]), "text": r["text"], "candidates": int(r["candidates"])})

    rec_by_pid: dict[str, dict[int, dict]] = {pid: {} for pid in wanted}
    for s in range(1, cell["rec_shards"] + 1):
        rp = _rec_hash(f"recognize/{cell['rec_prefix']}-s{s}of{cell['rec_shards']}/binary.jsonl.gz")
        with gzip.open(rp, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                pid = r["paper_id"]
                if pid in rec_by_pid:
                    cid = int(r["candidate_id"])
                    if cid in rec_by_pid[pid]: raise ValueError(f"duplicate recognize row ({pid}, {cid})")
                    rec_by_pid[pid][cid] = {"text": r["text"], "score": float(r["score"]), "l_yes": float(r["l_yes"]),
                                            "l_no": float(r["l_no"]), "label_mass": float(r["label_mass"])}
    for s in range(1, cell["answer_shards"] + 1):
        _rec_hash(f"answer/{cell['answer_tag']}-s{s}of{cell['answer_shards']}/candidates.jsonl.gz")
    return source_hashes, lists_by_pid, opts_by_pid, rec_by_pid


def _build_base_options(pid: str, p_opts: list[dict], p_rec: dict[int, dict]) -> list[dict]:
    if len(p_opts) != len(p_rec):
        raise ValueError(f"{pid}: pool options {len(p_opts)} != recognize {len(p_rec)}")
    out = []
    for o in sorted(p_opts, key=lambda x: x["option"]):
        sr = p_rec.get(o["option"])
        if sr is None:
            raise ValueError(f"{pid} opt {o['option']}: missing recognize row")
        if sr["text"] != o["text"]:
            raise ValueError(f"{pid} opt {o['option']}: text mismatch {o['text']!r} != {sr['text']!r}")
        out.append({
            "option": o["option"], "text": o["text"], "candidates": o["candidates"],
            "score": sr["score"], "l_yes": sr["l_yes"], "l_no": sr["l_no"],
            "label_mass": sr["label_mass"], "signal_state": "measured",
        })
    return out


def export_paper_cell(source_data: str | Path, split_manifest: str | Path, out_root: str | Path,
                      model: str, k: int, *, expected_manifest_sha256: str | None = CANONICAL_SPLIT_SHA256,
                      split_version: str | None = None, max_challengers: int = 10,
                      v2_bundle_path: str | Path | None = None) -> dict:
    """Stream-export one (model, K) Paper build+tune cell atomically with manifest, schema, hashes, and COMPLETE."""
    k = int(k)
    cell = views.PAPER_SOURCE_CELLS[(model, k)]
    src, mpath = Path(source_data), Path(split_manifest)
    man = views.load_split_manifest(mpath, expected_manifest_sha256)
    sv = split_version or mpath.stem
    runs_dir = src / "runs"
    views._check_cards(runs_dir, cell)
    papers, skipped_test = _load_all_allowed_papers(src / "inputs", man)
    wanted = set(papers)
    source_hashes, lists_by_pid, opts_by_pid, rec_by_pid = _hash_and_load_sources(runs_dir, cell, wanted, k)
    agg_src_sha = _aggregate_sha256(source_hashes)
    source_hashes["aggregate"] = agg_src_sha
    prompt_hashes = {"A": cell["prompt_sha256"]}

    cdir = Path(out_root) / f"{model}_k{k}"
    cdir.mkdir(parents=True, exist_ok=True)
    tmp_paths = {fn: cdir / f".{fn}.tmp" for fn in EXPORT_FILES}
    counts, n_opts, n_span, n_cands, n_pairs = {"build": 0, "tune": 0}, 0, 0, 0, 0
    semi_tid: int | None = None
    semi_samples_all: list[dict] = []
    seen_pids: set[str] = set()
    handles = {fn: gzip.GzipFile(tmp_paths[fn], "wb", mtime=0) for fn in EXPORT_FILES}
    try:
        for s in range(1, cell["answer_shards"] + 1):
            af = runs_dir / "answer" / f"{cell['answer_tag']}-s{s}of{cell['answer_shards']}" / "candidates.jsonl.gz"
            shard_ans: dict[str, dict[int, dict]] = {}
            shard_samples: list[dict] = []
            with gzip.open(af, "rt", encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line); pid, cid = r["paper_id"], int(r["candidate"])
                    if pid in wanted and cid < k:
                        shard_ans.setdefault(pid, {})[cid] = {col: r.get(col) for col in KEEP_COLS}
                        if len(shard_samples) < 200: shard_samples.append(r)
            if seen_pids & set(shard_ans):
                raise ValueError(f"{model} K{k} shard {s}: answer shards overlap on {len(seen_pids & set(shard_ans))} papers")
            if shard_samples:
                semi_samples_all.extend(shard_samples)
                if semi_tid is None:
                    chk = views.verify_semicolon_token_id(shard_samples, model=model)
                    if not chk["verified"] or chk["semi_token_id"] is None:
                        raise ValueError(f"{model} K{k} shard {s}: semicolon verification failed ({chk})")
                    semi_tid = int(chk["semi_token_id"])
            for pid in sorted(shard_ans):
                p, ans_p = papers[pid], shard_ans[pid]
                if cell["greedy_origin"] == "candidate_0":
                    if 0 not in ans_p: raise ValueError(f"{model} K{k} {pid}: missing candidate 0 for candidate_0 greedy_origin")
                    g_text, g_fin = ans_p[0]["text"] or "", ans_p[0]["finish_reason"] or "stop"
                else:
                    g_text, g_fin = p["greedy_text"], p["greedy_finish"]
                base_opts = _build_base_options(pid, opts_by_pid[pid], rec_by_pid[pid])
                enr = views.aggregate_option_signals(pid, base_opts, lists_by_pid[pid], ans_p, k, semi_token_id=semi_tid, reject_future_in_lists=False)
                n_opts += len(enr); n_span += sum(int(o["has_span"]) for o in enr)
                item = {
                    "schema_version": SCHEMA_VERSION, "schema": SCHEMA_VERSION, "task": "starts_choice",
                    "split_version": sv, "model": model, "model_revision": cell["model_revision"], "k": k,
                    "paper_id": pid, "item_id": pid, "block_id": p["block_id"], "part": p["part"],
                    "pool_run": cell["pool_run"], "lists_run": cell["lists_run"], "greedy_origin": cell["greedy_origin"],
                    "prompt_sha256": cell["prompt_sha256"], "prompt_hashes": prompt_hashes,
                    "source_sha256": agg_src_sha, "source_hashes": source_hashes,
                    "greedy_text": g_text, "greedy_finish": g_fin, "options": enr,
                }
                gold_row = {
                    "schema_version": SCHEMA_VERSION, "task": "starts_choice", "split_version": sv, "model": model, "k": k,
                    "paper_id": pid, "item_id": pid, "part": p["part"], "block_id": p["block_id"],
                    "citation_bin": p["citation_bin"], "gold": {"authors": p["gold_authors"]},
                }
                meta = {
                    "task": "starts_choice", "split_version": sv, "model": model, "model_revision": cell["model_revision"],
                    "prompt_sha256": cell["prompt_sha256"], "prompt_hashes": prompt_hashes, "pool_run": cell["pool_run"],
                    "greedy_origin": cell["greedy_origin"], "source_sha256": agg_src_sha, "source_hashes": source_hashes,
                    "block_id": p["block_id"], "part": p["part"],
                }
                c_recs = contract.build_candidate_records(item, meta)
                for cr, eo in zip(c_recs, enr):
                    for col in PATH_EXTRA + SPAN_EXTRA: cr[col] = eo.get(col)
                pr = proposals.build_paper_record(pid, g_text, g_fin, enr, k)
                exp_pairs = proposals.build_expanded_pairs(pr, max_challengers=max_challengers, strict_freq=False)
                p_recs = contract.build_pair_records(pr, exp_pairs, meta)
                handles["items_enriched.jsonl.gz"].write((json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8"))
                handles["gold_and_meta.jsonl.gz"].write((json.dumps(gold_row, ensure_ascii=False) + "\n").encode("utf-8"))
                if c_recs: handles["candidates.jsonl.gz"].write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in c_recs).encode("utf-8"))
                if p_recs: handles["pairs.jsonl.gz"].write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in p_recs).encode("utf-8"))
                counts[p["part"]] += 1; n_cands += len(c_recs); n_pairs += len(p_recs); seen_pids.add(pid)
            del shard_ans
    finally:
        for fh in handles.values(): fh.close()

    if seen_pids != wanted:
        raise ValueError(f"{model} K{k}: emitted {len(seen_pids)} != expected {len(wanted)}")
    semi_summary = views.verify_semicolon_token_id(semi_samples_all, model=model)
    if not semi_summary["verified"] or semi_summary["semi_token_id"] != semi_tid:
        raise ValueError(f"{model} K{k}: global semicolon verification failed ({semi_summary} vs {semi_tid})")
    for fn, tp in tmp_paths.items(): os.replace(tp, cdir / fn)
    file_info = {fn: {"sha256": sha256_file(cdir / fn), "bytes": (cdir / fn).stat().st_size} for fn in EXPORT_FILES}
    manifest_obj = {
        "schema_version": SCHEMA_VERSION, "task": "starts_choice", "split_version": sv,
        "split_manifest_sha256": man["sha256"], "model": model, "model_revision": cell["model_revision"],
        "k": k, "pool_run": cell["pool_run"], "lists_run": cell["lists_run"],
        "rec_prefix": cell["rec_prefix"], "rec_shards": cell["rec_shards"],
        "answer_tag": cell["answer_tag"], "answer_shards": cell["answer_shards"],
        "greedy_origin": cell["greedy_origin"], "prompt_sha256": cell["prompt_sha256"],
        "prompt_hashes": prompt_hashes, "source_sha256": agg_src_sha, "source_hashes": source_hashes,
        "max_challengers": int(max_challengers), "n_papers": len(seen_pids), "counts_by_part": counts,
        "test_rows_skipped": skipped_test, "n_options": n_opts, "n_span_aligned": n_span,
        "n_candidate_records": n_cands, "n_pair_records": n_pairs,
        "semicolon_check": semi_summary, "files": file_info,
    }
    write_text_atomic(cdir / "schema.json", json.dumps(contract.schema_spec_dict(), indent=2) + "\n")
    write_text_atomic(cdir / "manifest.json", json.dumps(manifest_obj, indent=2) + "\n")

    vrep = verify.verify_exported_cell(cdir, mpath, expected_manifest_sha256=expected_manifest_sha256, v2_bundle_path=v2_bundle_path)
    if vrep["status"] != "PASS":
        raise ValueError(f"{model} K{k}: verification failed: {vrep}")
    complete = {
        "status": "COMPLETE", "schema_version": SCHEMA_VERSION, "model": model, "k": k,
        "split_version": sv, "n_papers": len(seen_pids), "counts_by_part": counts,
        "test_rows_skipped": skipped_test, "n_options": n_opts, "n_span_aligned": n_span,
        "n_candidate_records": n_cands, "n_pair_records": n_pairs,
        "semicolon_check": semi_summary, "files": file_info, "verification": vrep,
    }
    write_text_atomic(cdir / "COMPLETE.json", json.dumps(complete, indent=2) + "\n")
    return complete
