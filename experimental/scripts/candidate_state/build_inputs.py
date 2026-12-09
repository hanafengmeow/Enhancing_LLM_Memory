"""Build the inputs of the study candidate_state (its README.md) on the CPU, once:

    python experimental/scripts/candidate_state/build_inputs.py \\
        --answer-runs starts_choice/data/runs/answer/2026-11-30_qwen3-32b_starts-all-v3-s{1..40}of40 \\
        --evaluate starts_choice/data/runs/evaluate/2026-12-01_qwen3-32b_starts-all-v3/papers.csv

Keeps the build and tune papers of split v3 only (the papers of name_state/papers.jsonl, the same open question word for
word; no test paper) and writes:

    candidate_state/candidates.jsonl.gz   every forced-start candidate of those papers (32 a paper), as starts_choice's
                                          answer step wrote it: text, finish_reason, the forced start, new_tokens and
                                          the model's own scores forward_sum and forward_mean (token ids and token log
                                          probabilities left out: the GPU pass recomputes them)
    candidate_state/model_choice.csv      per paper, starts_choice's evaluate columns of the model's own choice among
                                          the same candidates' lists (method_m: the mean over 4 orders of the option
                                          behind the number it wrote) and the greedy answer, with the paper's band

and prints their manifest lines.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2]                 # experimental/
INPUTS = FOLDER / "data" / "inputs"
OUT = INPUTS / "candidate_state"
KEEP = ("paper_id", "candidate", "text", "finish_reason", "start", "new_tokens", "forward_sum", "forward_mean")
CHOICE = ("paper_id", "part", "group", "citation_bin", "band", "block_id", "n_options", "orders", "options_written",
          "greedy_m", "greedy_m_strict", "method_m", "method_m_strict", "probable_m", "probable_m_strict")
N_CANDIDATES = 32


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answer-runs", nargs="+", required=True, help="starts_choice answer run folders (candidates.jsonl.gz each)")
    ap.add_argument("--evaluate", required=True, help="starts_choice evaluate run's papers.csv")
    a = ap.parse_args(argv)
    papers = {json.loads(line)["paper_id"]: json.loads(line) for line in open(INPUTS / "name_state" / "papers.jsonl", encoding="utf-8")}
    if any(p["part"] not in ("build", "tune") for p in papers.values()):
        raise SystemExit("name_state/papers.jsonl holds a paper that is not build or tune")

    rows, sources = [], []
    for run in a.answer_runs:
        file = Path(run) / "candidates.jsonl.gz"
        sources.append(f"{file} (sha256 {sha(file)})")
        with gzip.open(file, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["paper_id"] in papers:                  # a test paper is never copied
                    rows.append({"answer_id": f"{r['paper_id']}|{r['candidate']}", **{k: r[k] for k in KEEP}})
    by_paper = {}
    for r in rows:
        by_paper.setdefault(r["paper_id"], []).append(r["candidate"])
    bad = [p for p in papers if sorted(by_paper.get(p, [])) != list(range(N_CANDIDATES))]
    if bad or len(rows) != N_CANDIDATES * len(papers):
        raise SystemExit(f"{len(bad)} papers without exactly candidates 0..{N_CANDIDATES - 1}, e.g. {bad[:3]}")
    rows.sort(key=lambda r: (r["paper_id"], r["candidate"]))

    choice = [{k: r[k] for k in CHOICE} for r in csv.DictReader(open(a.evaluate, encoding="utf-8")) if r["paper_id"] in papers]
    if sorted(r["paper_id"] for r in choice) != sorted(papers):
        raise SystemExit(f"{a.evaluate}: not one row for each build and tune paper")
    choice.sort(key=lambda r: r["paper_id"])

    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(OUT / "candidates.jsonl.gz", "wb", mtime=0) as f:        # mtime 0: the same bytes on a rebuild
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
    with open(OUT / "model_choice.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(CHOICE))
        w.writeheader()
        w.writerows(choice)
    print(json.dumps({"papers": len(papers), "candidates": len(rows), "model_choice_rows": len(choice)}))
    src = "; ".join(sources)
    print(f'candidate_state/candidates.jsonl.gz,"built by experimental/scripts/candidate_state/build_inputs.py: the build and '
          f'tune papers of name_state/papers.jsonl from {src}",{sha(OUT / "candidates.jsonl.gz")}')
    print(f'candidate_state/model_choice.csv,"built by experimental/scripts/candidate_state/build_inputs.py: the build and '
          f'tune rows and the columns {" ".join(CHOICE)} of {a.evaluate} (sha256 {sha(Path(a.evaluate))})",{sha(OUT / "model_choice.csv")}')


if __name__ == "__main__":
    main()
