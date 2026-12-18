"""Independent integrity verifier, V2 overlap parity checker, and run-card recorder for views_v1."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path

from shared_core.common.files import write_text_atomic
from shared_core.common.runs import COMPLETE, STARTED, check_settings, experiment_entry, new_run_dir, write_run_card

from .. import SCHEMA_VERSION, contract, views

FORBIDDEN_IN_FEATURES = frozenset({"gold", "gold_authors", "citation_bin", "group", "delta_m", "delta_recall", "y_cls", "labels"})
A_NUM_FIELDS = ("score", "l_yes", "l_no", "label_mass")
PATH_NUM_FIELDS = (
    "path_prob_sum", "path_mean_prob_sum", "path_fmean_max", "path_fmean_mean", "path_fsum_max",
    "start_rank_min", "start_rank_mean", "start_logp_max", "first_pos_frac", "rel_pos_mean",
)
SPAN_NUM_FIELDS = (
    "span_cov_frac", "span_logp_mean_max", "span_logp_mean_avg",
    "span_logp_min_max", "span_first_tok_logp_max", "span_minus_path_fmean",
)
EXPORT_FILES = ("items_enriched.jsonl.gz", "gold_and_meta.jsonl.gz", "candidates.jsonl.gz", "pairs.jsonl.gz")
STUDY = "selector_v3a"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_v2_overlap(cell_dir: str | Path, v2_bundle_path: str | Path, tol: float = 1e-12) -> dict:
    """Compare exported cell against an existing read-only V2 bundle across all overlapping papers."""
    cdir, vp = Path(cell_dir), Path(v2_bundle_path)
    v2_rows: dict[str, dict] = {}
    with gzip.open(vp, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            pid = r["paper_id"]
            if pid in v2_rows:
                raise ValueError(f"{vp.name}: duplicate paper_id {pid}")
            v2_rows[pid] = r

    items_by_pid: dict[str, dict] = {}
    with gzip.open(cdir / "items_enriched.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["paper_id"] in v2_rows:
                items_by_pid[r["paper_id"]] = r
    gold_by_pid: dict[str, dict] = {}
    with gzip.open(cdir / "gold_and_meta.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["paper_id"] in v2_rows:
                gold_by_pid[r["paper_id"]] = r

    missing = sorted(set(v2_rows) - set(items_by_pid))
    if missing:
        raise ValueError(f"{cdir.name} vs {vp.name}: missing {len(missing)} V2 overlap papers, first {missing[:3]}")

    max_diff = 0.0
    n_opts = 0
    for pid, vr in v2_rows.items():
        it, gm = items_by_pid[pid], gold_by_pid[pid]
        if it["part"] != vr["part"] or int(it["block_id"]) != int(vr["block_id"]):
            raise ValueError(f"{pid}: part/block mismatch vs V2")
        if str(gm["citation_bin"]) != str(vr["citation_bin"]) or gm["gold"]["authors"] != vr["gold"]["authors"]:
            raise ValueError(f"{pid}: citation_bin/gold mismatch vs V2")
        if (it["greedy_text"] or "") != (vr["greedy_text"] or "") or (it["greedy_finish"] or "stop") != (vr["greedy_finish"] or "stop"):
            raise ValueError(f"{pid}: greedy text/finish mismatch vs V2")
        eo = sorted(it["options"], key=lambda o: int(o["option"]))
        vo = sorted(vr["options"], key=lambda o: int(o["option"]))
        if len(eo) != len(vo):
            raise ValueError(f"{pid}: option count mismatch {len(eo)} != {len(vo)}")
        for a, b in zip(eo, vo):
            n_opts += 1
            if int(a["option"]) != int(b["option"]) or a["text"] != b["text"] or int(a["candidates"]) != int(b["candidates"]):
                raise ValueError(f"{pid} opt {b['option']}: id/text/candidates mismatch vs V2")
            for f in ("has_path", "has_span", "cand0_present"):
                if int(a[f]) != int(b[f]):
                    raise ValueError(f"{pid} opt {b['option']}: flag {f} mismatch {a[f]} != {b[f]}")
            for f in A_NUM_FIELDS + PATH_NUM_FIELDS + SPAN_NUM_FIELDS:
                d = abs(float(a[f]) - float(b[f]))
                if d > max_diff:
                    max_diff = d
                if d > tol:
                    raise ValueError(f"{pid} opt {b['option']}: {f} mismatch {a[f]} vs {b[f]} (diff={d})")
    return {"status": "PASS", "v2_bundle": vp.name, "n_overlap_papers": len(v2_rows), "n_options_checked": n_opts, "max_abs_diff": max_diff}


def _check_option_list(pid: str, k: int, opts: list[dict]) -> tuple[dict[int, str], int]:
    prev_id, texts, n_span = -1, set(), 0
    by_id: dict[int, str] = {}
    for o in opts:
        bad = FORBIDDEN_IN_FEATURES & set(o)
        if bad:
            raise ValueError(f"{pid} opt {o.get('option')}: forbidden keys {sorted(bad)}")
        oid, txt, freq = int(o["option"]), o["text"], int(o["candidates"])
        if oid <= prev_id or txt in texts or not txt or not (1 <= freq <= k):
            raise ValueError(f"{pid} opt {oid}: invalid id order, text, or frequency {freq} for K={k}")
        prev_id = oid
        texts.add(txt)
        by_id[oid] = txt
        ss, s2 = o["supporting_starts"], o["support_starts"]
        if ss != s2 or len(ss) != freq or sorted(set(ss)) != list(ss) or any(s < 0 or s >= k for s in ss):
            raise ValueError(f"{pid} opt {oid}: invalid supporting_starts {ss} (k={k}, freq={freq})")
        for sf in A_NUM_FIELDS:
            if not math.isfinite(float(o[sf])):
                raise ValueError(f"{pid} opt {oid}: non-finite {sf}={o[sf]!r}")
        if int(o["has_span"]) == 1:
            n_span += 1
            if o.get("span_len") is None or float(o["span_len"]) <= 0:
                raise ValueError(f"{pid} opt {oid}: has_span=1 but invalid span_len={o.get('span_len')!r}")
        else:
            if o.get("span_len") is not None:
                raise ValueError(f"{pid} opt {oid}: has_span=0 but span_len={o.get('span_len')!r}")
            for sf in SPAN_NUM_FIELDS:
                if o.get(sf) not in (None, 0, 0.0):
                    raise ValueError(f"{pid} opt {oid}: has_span=0 but {sf}={o.get(sf)!r}")
    return by_id, n_span


def verify_exported_cell(cell_dir: str | Path, split_manifest: str | Path, *,
                         expected_manifest_sha256: str | None = None,
                         v2_bundle_path: str | Path | None = None) -> dict:
    """Verify hashes, counts, split/block isolation, label separation, schema invariants, and optional V2 overlap."""
    cdir = Path(cell_dir)
    man = views.load_split_manifest(split_manifest, expected_manifest_sha256)
    meta = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    k = int(meta["k"])
    for fn in EXPORT_FILES:
        actual = _sha256(cdir / fn)
        if actual != meta["files"][fn]["sha256"]:
            raise ValueError(f"{cdir.name}/{fn}: sha256 mismatch vs manifest.json")

    counts = {"build": 0, "tune": 0}
    seen: set[str] = set()
    blks: dict[str, set[int]] = {"build": set(), "tune": set()}
    pools: dict[str, dict[int, str]] = {}
    n_test_leaked = n_opts = n_span = 0
    with gzip.open(cdir / "items_enriched.jsonl.gz", "rt", encoding="utf-8") as fi, \
         gzip.open(cdir / "gold_and_meta.jsonl.gz", "rt", encoding="utf-8") as fg:
        for li, lg in zip(fi, fg):
            it, gm = json.loads(li), json.loads(lg)
            if FORBIDDEN_IN_FEATURES & set(it):
                raise ValueError(f"{it.get('paper_id')}: forbidden keys in items_enriched")
            pid, part, blk = it["paper_id"], it["part"], int(it["block_id"])
            if pid in man["test_ids"] or part == "test":
                n_test_leaked += 1
                raise ValueError(f"test paper {pid} leaked into {cdir.name}")
            if pid in seen or pid != gm["paper_id"] or part != gm["part"] or blk != int(gm["block_id"]):
                raise ValueError(f"{pid}: duplicate or misaligned items_enriched vs gold_and_meta")
            if man["allowed"].get(pid) != part:
                raise ValueError(f"{pid}: part {part!r} disagrees with manifest")
            seen.add(pid)
            counts[part] += 1
            blks[part].add(blk)
            by_id, sp = _check_option_list(pid, k, it["options"])
            pools[pid] = by_id
            n_opts += len(it["options"])
            n_span += sp
        if next(fi, None) is not None or next(fg, None) is not None:
            raise ValueError(f"{cdir.name}: line count mismatch items_enriched vs gold_and_meta")

    if seen != set(man["allowed"]) or (blks["build"] & blks["tune"]):
        raise ValueError(f"{cdir.name}: paper set mismatch or build/tune block overlap")

    n_cand = 0
    c_keys: set[tuple] = set()
    with gzip.open(cdir / "candidates.jsonl.gz", "rt", encoding="utf-8") as fc:
        for line in fc:
            r = json.loads(line)
            if FORBIDDEN_IN_FEATURES & set(r) or r.get("part") == "test" or r.get("item_id") in man["test_ids"]:
                raise ValueError(f"invalid candidate record on {r.get('item_id')}")
            key = tuple(r[f] for f in contract.CANDIDATE_KEY_FIELDS)
            if key in c_keys:
                raise ValueError(f"duplicate candidate key {key}")
            c_keys.add(key)
            contract.assert_no_future_starts(r["supporting_starts"], k, f"cand {key}")
            n_cand += 1

    n_pair = 0
    p_keys: set[tuple] = set()
    with gzip.open(cdir / "pairs.jsonl.gz", "rt", encoding="utf-8") as fp:
        for line in fp:
            r = json.loads(line)
            if FORBIDDEN_IN_FEATURES & set(r) or r.get("part") == "test" or r.get("item_id") in man["test_ids"]:
                raise ValueError(f"invalid pair record on {r.get('item_id')}")
            key = tuple(r[f] for f in contract.PAIR_KEY_FIELDS)
            if key in p_keys or int(r["incumbent_slot"]) < 0:
                raise ValueError(f"duplicate or negative-slot pair key {key}")
            pid_p = r["item_id"]
            if int(r["candidate_id"]) not in pools[pid_p] or pools[pid_p][int(r["candidate_id"])] != r["candidate_text"]:
                raise ValueError(f"pair {key}: challenger not matching pool")
            p_keys.add(key)
            n_pair += 1

    v2_res = verify_v2_overlap(cdir, v2_bundle_path) if (v2_bundle_path and Path(v2_bundle_path).is_file()) else None
    return {
        "status": "PASS", "n_papers": len(seen), "counts_by_part": counts, "n_test_leaked": n_test_leaked,
        "n_options": n_opts, "n_span_aligned": n_span, "n_candidate_records": n_cand, "n_pair_records": n_pair,
        "v2_overlap": v2_res,
    }


def record_export_run(config_path: str | Path, tag: str, cell_reports: list[dict], settings: dict) -> Path:
    """Record a tracked run.json + README.md summarizing views_v1 export (zero raw files, zero local paths)."""
    run_dir = new_run_dir(STUDY, "paper-all", tag)
    full_settings = {**settings, "schema_version": SCHEMA_VERSION, "is_export_only": True, "no_model_fitting": True}
    check_settings(run_dir, full_settings)
    write_run_card(run_dir, status=STARTED, settings=full_settings, **experiment_entry(Path(config_path)), inputs=[], upstream_runs=[])
    summary = [
        {"model": r["model"], "k": r["k"], "status": r["status"], "n_papers": r["n_papers"],
         "build": r["counts_by_part"]["build"], "tune": r["counts_by_part"]["tune"],
         "test_skipped": r["test_rows_skipped"], "n_options": r["n_options"], "n_span_aligned": r["n_span_aligned"],
         "n_candidates": r["n_candidate_records"], "n_pairs": r["n_pair_records"],
         "semi_token_id": r["semicolon_check"]["semi_token_id"],
         "semi_checked": r["semicolon_check"]["n_checked_rows"],
         "semi_agreed": r["semicolon_check"]["n_agreed_rows"],
         "v2_overlap_papers": (r["verification"]["v2_overlap"] or {}).get("n_overlap_papers"),
         "v2_max_abs_diff": (r["verification"]["v2_overlap"] or {}).get("max_abs_diff"),
         "items_sha256": r["files"]["items_enriched.jsonl.gz"]["sha256"],
         "gold_sha256": r["files"]["gold_and_meta.jsonl.gz"]["sha256"],
         "candidates_sha256": r["files"]["candidates.jsonl.gz"]["sha256"],
         "pairs_sha256": r["files"]["pairs.jsonl.gz"]["sha256"]}
        for r in cell_reports
    ]
    write_run_card(run_dir, written={"n_cells": len(cell_reports), "cells": summary},
                   headline={"all_complete": all(r["status"] == "COMPLETE" for r in cell_reports),
                             "zero_test_leaked": all(r["verification"]["n_test_leaked"] == 0 for r in cell_reports)})
    lines = [
        f"# {run_dir.name}", "",
        "Label-separated Paper build+tune `views_v1` export card (raw files stay untracked under `experimental/data/inputs/selector_v3a/views_v1/`).",
        "No model was fitted and no test-split label was accessed.", "",
        "| model | K | papers | build | tune | test_skipped | opts | span | semi | pairs | v2_overlap | v2_max_diff | items_sha256[:12] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in summary:
        v2p = "" if s["v2_overlap_papers"] is None else str(s["v2_overlap_papers"])
        v2d = "" if s["v2_max_abs_diff"] is None else f"{s['v2_max_abs_diff']:.2e}"
        lines.append(f"| {s['model']} | {s['k']} | {s['n_papers']} | {s['build']} | {s['tune']} | {s['test_skipped']} | "
                     f"{s['n_options']} | {s['n_span_aligned']} | {s['semi_token_id']} | {s['n_pairs']} | "
                     f"{v2p} | {v2d} | `{s['items_sha256'][:12]}` |")
    write_text_atomic(run_dir / "README.md", "\n".join(lines) + "\n")
    write_run_card(run_dir, status=COMPLETE)
    return run_dir
