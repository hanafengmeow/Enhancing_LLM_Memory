"""Read-only A0 parity verifier against sibling carbon-selector V2 inputs and run summary (no model fitting)."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from experimental.selector_v3a import features, proposals

DEFAULT_CARBON = Path(__file__).resolve().parents[4] / "carbon-selector"


def verify_v2_parity(carbon_root: Path, feature_sample: int = 200) -> dict:
    """Verify exact V2 build pair/event counts and 58-feature vector parity (strictly read-only)."""
    v2_in = carbon_root / "experimental" / "data" / "inputs" / "learned_revision_gen" / "qwen3-32b_k32_build_tune.jsonl.gz"
    v2_run = carbon_root / "experimental" / "data" / "runs" / "learned_revision_gen" / "2026-12-18_qwen3-32b_c502030-qwen3-k32-v1"
    if not v2_in.is_file() or not v2_run.is_dir():
        raise FileNotFoundError("sibling carbon-selector V2 snapshot or run not found")

    build_rows = []
    with gzip.open(v2_in, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["part"] == "build":
                build_rows.append(r)

    recs = [proposals.build_paper_record(r["paper_id"], r["greedy_text"], r["greedy_finish"], r["options"], r["k"]) for r in build_rows]
    pairs_u = [proposals.build_expanded_pairs(rec, max_challengers=10, strict_freq=False) for rec in recs]

    n_pairs = pos_dm = neg_dm = zero_dm = 0
    for r, rec, ps in zip(build_rows, recs, pairs_u):
        for lab in proposals.label_pair_outcomes(rec, ps, r["gold"]["authors"]):
            n_pairs += 1
            if lab["delta_m"] > 0:
                pos_dm += 1
            elif lab["delta_m"] < 0:
                neg_dm += 1
            else:
                zero_dm += 1

    ev_ref = None
    with open(v2_run / "events.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] == "qwen3-32b_k32_build" and row["pair_mode"] == "rematch_unlocked":
                ev_ref = {k: int(row[k]) for k in ("n_pairs", "pos_dm", "zero_dm", "neg_dm")}
    assert ev_ref == {"n_pairs": n_pairs, "pos_dm": pos_dm, "zero_dm": zero_dm, "neg_dm": neg_dm}, (ev_ref, n_pairs, pos_dm, zero_dm, neg_dm)

    # Compare 58-feature values against carbon-selector implementation if importable in a clean path
    sub_recs, sub_ps = recs[:feature_sample], pairs_u[:feature_sample]
    X_new, names_new = features.pair_feature_matrix(sub_recs, sub_ps, feature_set="freq_a_path_span")
    audit = features.audit_feature_matrix(X_new, names_new, requested=features.V2_58_FEATURES)

    max_abs_diff = None
    ref_src = carbon_root / "experimental" / "src"
    if ref_src.is_dir():
        import os
        import subprocess
        import sys
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            in_pkl = Path(td) / "sub.json"
            out_npz = Path(td) / "ref.npz"
            in_pkl.write_text(json.dumps([
                {"paper_id": r["paper_id"], "greedy_text": r["greedy_text"], "greedy_finish": r["greedy_finish"],
                 "options": r["options"], "k": r["k"], "pairs": ps}
                for r, ps in zip(build_rows[:feature_sample], sub_ps)
            ]), encoding="utf-8")
            code = (
                "import json, sys, numpy as np\n"
                "from experimental.learned_revision_gen import features as vf\n"
                "from experimental.learned_revision import proposals as vp\n"
                "rows = json.load(open(sys.argv[1]))\n"
                "recs = [vp.build_paper_record(r['paper_id'], r['greedy_text'], r['greedy_finish'], r['options'], r['k']) for r in rows]\n"
                "X, names = vf.pair_gen_feature_matrix(recs, [r['pairs'] for r in rows], feature_set='freq_a_path_span')\n"
                "np.savez(sys.argv[2], X=X, names=np.array(names, dtype=object))\n"
            )
            env = {**os.environ, "PYTHONPATH": f"{carbon_root}/src:{carbon_root}/core/src:{carbon_root}/experimental/src"}
            subprocess.run([sys.executable, "-c", code, str(in_pkl), str(out_npz)], check=True, env=env, cwd=str(carbon_root))
            ref_data = np.load(out_npz, allow_pickle=True)
            names_ref = tuple(str(x) for x in ref_data["names"].tolist())
            X_ref = np.asarray(ref_data["X"], dtype=np.float64)
            assert names_ref == tuple(names_new), (names_ref, names_new)
            max_abs_diff = float(np.max(np.abs(X_new - X_ref))) if X_new.size else 0.0
            assert max_abs_diff == 0.0, f"feature parity diff={max_abs_diff}"

    return {
        "n_build_papers": len(build_rows),
        "unlocked_events": ev_ref,
        "feature_sample_papers": len(sub_recs),
        "feature_sample_pairs": audit["n_rows"],
        "feature_cols": audit["n_cols"],
        "feature_schema_hash": audit["schema_hash"],
        "max_abs_diff_vs_v2": max_abs_diff,
        "status": "PASS",
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--carbon-root", default=str(DEFAULT_CARBON), help="read-only carbon-selector worktree root")
    ap.add_argument("--feature-sample", type=int, default=200, help="number of build papers for 58-feature parity check")
    a = ap.parse_args(argv)
    print(json.dumps(verify_v2_parity(Path(a.carbon_root), feature_sample=a.feature_sample), indent=2))


if __name__ == "__main__":
    main()
