"""starts_choice, the input file of the answer step, built once on the CPU (starts_choice/src/starts_choice/answer/cohort.py):

    python starts_choice/scripts/answer/build_inputs.py --pairs <pairs jsonl> --samples <samples jsonl.gz extract> \\
        --part test --out papers_test_v3.jsonl --n-ordinary 32
    python starts_choice/scripts/answer/build_inputs.py --pairs <pairs jsonl> --part build --out papers_build_v3.jsonl \\
        --n-ordinary 0          (no stored samples: an input for the starts pool only)

Every paper of the pairs file (a copy of CAA-2's pairs run of that part) gets one row: the open question, the stored
greedy answer, its first stored samples exactly as generated (gen-select's sample run, T = 0.7) and, apart, its true
authors. Writes starts_choice/data/inputs/<--out> and prints the line for data/inputs/manifest.csv. Refused: a row of
another part than --part; a paper with fewer than --n-ordinary stored samples or with sample indices that are not
0 .. k-1.
"""

from __future__ import annotations

import argparse
import json

from shared_core.common.config import path, use_experiment

from starts_choice.answer.cohort import build_inputs

EXPERIMENT = "starts_choice"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, help="the pairs file of the part (JSON lines)")
    ap.add_argument("--samples", default=None, help="the stored samples of its papers (JSON lines, gzip); none with --n-ordinary 0")
    ap.add_argument("--part", required=True, help="the part of the split every row must be of (test)")
    ap.add_argument("--out", required=True, help="the file name under starts_choice/data/inputs/")
    ap.add_argument("--n-ordinary", type=int, required=True,
                    help="stored samples per paper in the method's view; 0: none (an input for the starts pool only)")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    try:
        built = build_inputs(a.pairs, a.samples, a.part, path("data") / "inputs" / a.out, a.n_ordinary)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    print(json.dumps({"papers": built["papers"], "groups": built["groups"]}))
    print(built["manifest_line"])
    return built


if __name__ == "__main__":
    main()
