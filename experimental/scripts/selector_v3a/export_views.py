"""CLI to stream-export and verify label-separated Paper build+tune views_v1 cells (no real fitting, no test)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from shared_core.common.config import use_experiment

from experimental.selector_v3a.export import exporter, verify

V2_BUNDLE_NAMES = {
    ("qwen3-32b", 32): "qwen3-32b_k32_build_tune.jsonl.gz",
    ("qwen3-32b", 16): "qwen3-32b_k16_tune.jsonl.gz",
    ("qwen3-32b", 8): "qwen3-32b_k8_tune.jsonl.gz",
    ("qwen2.5-72b", 32): "qwen2.5-72b_k32_tune.jsonl.gz",
    ("llama-3.3-70b", 32): "llama-3.3-70b_k32_tune.jsonl.gz",
}


def _parse_cells(spec: str) -> list[tuple[str, int]]:
    if spec == "priority3":
        return list(exporter.PRIORITY_3_CELLS)
    if spec == "remaining6":
        return list(exporter.REMAINING_6_CELLS)
    if spec == "all9":
        return list(exporter.ALL_9_CELLS)
    out = []
    for part in spec.split(","):
        m, k = part.strip().split(":")
        out.append((m.strip(), int(k.strip())))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", default="experimental/config/selector_v3a/export_views_v1.yaml")
    ap.add_argument("--source-data", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--out-root", default="experimental/data/inputs/selector_v3a/views_v1")
    ap.add_argument("--cells", default="priority3")
    ap.add_argument("--v2-inputs-dir", default=None)
    ap.add_argument("--run-tag", default=None)
    ap.add_argument("--verify-existing", action="store_true", help="Include already-exported complete cells in run card")
    a = ap.parse_args(argv)

    use_experiment("experimental")
    cfg_path = Path(a.exp).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    expected_sha = cfg["split_manifest_sha256"]
    max_rem = int(cfg["max_challengers"])
    out_root = Path(a.out_root)
    v2_dir = Path(a.v2_inputs_dir) if a.v2_inputs_dir else None

    reports = []
    for model, k in _parse_cells(a.cells):
        v2p = (v2_dir / V2_BUNDLE_NAMES[(model, k)]) if (v2_dir and (model, k) in V2_BUNDLE_NAMES) else None
        rep = exporter.export_paper_cell(
            a.source_data, a.split_manifest, out_root, model, k,
            expected_manifest_sha256=expected_sha, max_challengers=max_rem, v2_bundle_path=v2p,
        )
        print(json.dumps({
            "model": model, "k": k, "status": rep["status"], "n_papers": rep["n_papers"],
            "n_options": rep["n_options"], "n_span_aligned": rep["n_span_aligned"],
            "semi_token_id": rep["semicolon_check"]["semi_token_id"],
            "v2_overlap": rep["verification"]["v2_overlap"],
        }))
        reports.append(rep)

    if a.verify_existing:
        seen = {(r["model"], r["k"]) for r in reports}
        for model, k in exporter.ALL_9_CELLS:
            if (model, k) in seen:
                continue
            cdir = out_root / f"{model}_k{k}"
            if (cdir / "COMPLETE.json").is_file():
                meta = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
                v2p = (v2_dir / V2_BUNDLE_NAMES[(model, k)]) if (v2_dir and (model, k) in V2_BUNDLE_NAMES) else None
                vr = verify.verify_exported_cell(cdir, a.split_manifest, expected_manifest_sha256=expected_sha, v2_bundle_path=v2p)
                reports.append({**meta, "status": "COMPLETE", "verification": vr})

    if a.run_tag:
        run_dir = verify.record_export_run(
            cfg_path, a.run_tag, reports,
            {"split_version": cfg["split_version"], "split_manifest_sha256": expected_sha,
             "max_challengers": max_rem, "cells_requested": a.cells, "verify_existing": bool(a.verify_existing)},
        )
        print(json.dumps({"run": run_dir.name}))


if __name__ == "__main__":
    main()
