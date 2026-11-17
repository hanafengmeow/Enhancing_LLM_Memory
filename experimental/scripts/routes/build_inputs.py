"""Build the cohort of the study routes on the CPU, once (experimental/src/experimental/routes/README.md):

    python experimental/scripts/routes/build_inputs.py --pairs experimental/data/inputs/reverse_score/pairs_tune_v3.jsonl \\
        --groups <gen_select group run>/groups.jsonl.gz [--cold-bins 0-2 3-4 5-8 9-16 17-32] [--group known]

The cohort is every known pair of the pairs file that BiPO scored (both rewritten sides non-empty and different: 560)
in a cold citation bin (176). Per paper: the open question, the greedy answer, the first 8 stored samples and the 6 top lists by total probability of
gen-select's group run (T = 0.7, 100 samples, the chat prompt), every name spelling of those samples, and, apart under
``gold``, the true authors. Writes experimental/data/inputs/routes/papers.jsonl and prints its manifest line. A test
paper is refused.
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
        if usable and p["group"] == a.group and p["citation_bin"] in a.cold_bins:
            pairs[p["paper_id"]] = p
    rows = {}
    with gzip.open(a.groups, "rt", encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if g["paper_id"] in pairs:
                rows[g["paper_id"]] = build_row(pairs[g["paper_id"]], g, N_ORDINARY, N_ALTERNATIVES)
    missing = sorted(set(pairs) - set(rows))
    if missing:
        raise SystemExit(f"{len(missing)} cohort papers are not in the group run, e.g. {missing[:3]}")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "papers.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(rows[pid], ensure_ascii=False) + "\n" for pid in pairs)       # the pairs file's order
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()                          # noqa: E731
    print(json.dumps({"papers": len(rows), "bins": sorted({r["citation_bin"] for r in rows.values()})}))
    print(f'routes/papers.jsonl,"built by experimental/scripts/routes/build_inputs.py from {a.pairs} (sha256 {sha(a.pairs)}) '
          f'and {a.groups} (sha256 {sha(a.groups)}); group {a.group}, bins {" ".join(a.cold_bins)}",{sha(out)}')


if __name__ == "__main__":
    main()
