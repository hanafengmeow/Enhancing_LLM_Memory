"""Build the cohort of the study prefix on the CPU, once:

    python experimental/scripts/prefix/build_inputs.py --samples <the 56,600-line extract of the 566 known tune papers>

The routes cohort (routes/papers_all_bins.jsonl: 566 known tune questions) with every one of a question's 100 stored
samples in the method's view (``ordinary_samples``), so the equal-cost ordinary arm can take samples after the first
32 without reading the evaluation part. Everything else is copied unchanged. Writes
experimental/data/inputs/prefix/papers.jsonl and prints its manifest line. A test paper is refused.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from experimental.routes.cohort import stored_samples

INPUTS = Path(__file__).resolve().parents[2] / "data" / "inputs"


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--source", default="routes/papers_all_bins.jsonl")
    ap.add_argument("--out", default="prefix/papers.jsonl")
    a = ap.parse_args(argv)
    src = INPUTS / a.source
    papers = [json.loads(l) for l in open(src, encoding="utf-8")]
    ids = {p["paper_id"] for p in papers}
    samples = {pid: [] for pid in ids}
    with gzip.open(a.samples, "rt", encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            if s["paper_id"] in samples:
                samples[s["paper_id"]].append(s)
    out = INPUTS / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for p in papers:
            every = stored_samples(samples[p["paper_id"]])
            if [s["text"] for s in every[:len(p["ordinary_samples"])]] != [s["text"] for s in p["ordinary_samples"]]:
                raise SystemExit(f"{p['paper_id']}: the extract's first samples differ from the routes cohort's")
            f.write(json.dumps({**p, "ordinary_samples": every}, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    src_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    ext_sha = hashlib.sha256(Path(a.samples).read_bytes()).hexdigest()
    print(f'{a.out},"built by experimental/scripts/prefix/build_inputs.py from {a.source} (sha256 {src_sha}) with every '
          f'stored sample in the method view, from the extract {ext_sha} of gen_select\'s sample run '
          f'2026-10-29_qwen3-32b_t07-nocut-n100 (the same extract as {a.source}); {len(papers)} questions",{sha}')
    return out


if __name__ == "__main__":
    main()
