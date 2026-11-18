"""Build the cohort of the study routes on the CPU, once (experimental/src/experimental/routes/README.md):

    python experimental/scripts/routes/build_inputs.py --pairs experimental/data/inputs/reverse_score/pairs_tune_v3.jsonl \\
        --groups <gen_select group run>/groups.jsonl.gz --samples <gen_select sample run>/samples.jsonl.gz \\
        [--cold-bins 0-2 3-4 5-8 9-16 17-32] [--group known] [--out papers_v2.jsonl]

The cohort is every known pair of the pairs file that BiPO scored (both rewritten sides non-empty and different: 560)
in a cold citation bin (176). Per paper (experimental/routes/cohort.py): the open question, the greedy answer and the
first 8 of the paper's 100 stored samples exactly as generated (gen-select's sample run, T = 0.7, the chat prompt; a
file holding at least the cohort's rows), and apart the true authors and the evaluation part (the 100 samples, and the
6 top lists by total probability of gen-select's group run). Writes experimental/data/inputs/routes/<--out> and prints
its manifest line. A test paper is refused. Version 1 (papers.jsonl) took the first samples from the group run's shown
texts; it stays as the smoke run used it.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from experimental.routes.cohort import build_row

OUT = Path(__file__).resolve().parents[2] / "data" / "inputs" / "routes"
N_ORDINARY, N_ALTERNATIVES = 8, 6
COLD = ("0-2", "3-4", "5-8", "9-16", "17-32")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", default="papers_v2.jsonl")
    ap.add_argument("--n-ordinary", type=int, default=N_ORDINARY, help="stored samples per paper in the method's view")
    ap.add_argument("--every-paper", action="store_true",
                    help="every paper of the group, also the 6 whose rewritten pair BiPO could not score (free answers only)")
    ap.add_argument("--cold-bins", nargs="+", default=list(COLD))
    ap.add_argument("--group", default="known")
    a = ap.parse_args(argv)
    pairs = {}
    for line in open(a.pairs, encoding="utf-8"):
        p = json.loads(line)
        if p["part"] not in ("build", "tune"):
            raise SystemExit(f"{p['paper_id']} is a {p['part']} paper: never copied")
        gold, greedy = p["y_plus_rewritten"], p["y_minus_rewritten"]
        usable = bool(gold.strip()) and bool(greedy.strip()) and gold != greedy     # the 560 pairs BiPO and reverse_score scored
        if (usable or a.every_paper) and p["group"] == a.group and p["citation_bin"] in a.cold_bins:
            pairs[p["paper_id"]] = p
    samples = {pid: [] for pid in pairs}
    with gzip.open(a.samples, "rt", encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            if s["paper_id"] in samples:
                samples[s["paper_id"]].append(s)
    rows = {}
    with gzip.open(a.groups, "rt", encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if g["paper_id"] in pairs:
                rows[g["paper_id"]] = build_row(pairs[g["paper_id"]], g, samples[g["paper_id"]], a.n_ordinary, N_ALTERNATIVES)
    missing = sorted(set(pairs) - set(rows))
    if missing:
        raise SystemExit(f"{len(missing)} cohort papers are not in the group run, e.g. {missing[:3]}")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / a.out
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(rows[pid], ensure_ascii=False) + "\n" for pid in pairs)       # the pairs file's order
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()                          # noqa: E731
    print(json.dumps({"papers": len(rows), "bins": sorted({r["citation_bin"] for r in rows.values()})}))
    print(f'routes/{a.out},"built by experimental/scripts/routes/build_inputs.py from {a.pairs} (sha256 {sha(a.pairs)}), '
          f'{a.groups} (sha256 {sha(a.groups)}) and {a.samples} (sha256 {sha(a.samples)}); group {a.group}, '
          f'bins {" ".join(a.cold_bins)}, {a.n_ordinary} samples in the view",{sha(out)}')


if __name__ == "__main__":
    main()
