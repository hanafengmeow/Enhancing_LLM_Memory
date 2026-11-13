"""Build the inputs of the study name_state (its README.md) on the CPU, once:

    python experimental/scripts/name_state/build_inputs.py --groups <gen_select group run>/groups.jsonl.gz \\
        --pairs-build bipo/data/inputs/pairs_build_v3.jsonl --pairs-tune bipo/data/inputs/pairs_tune_v3.jsonl

For every build and tune paper of split v3 (the two pairs files; no test paper) it chooses the answers whose names the
GPU step will read, all written by the model itself:

    greedy       Step 1's greedy answer (the pairs file's y_minus)
    top          the paper's 3 distinct sampled lists ranked first by total probability (gen-select's group run)
    true_name    up to 3 more sampled lists that name a true author, in total-probability order

`true_name` is chosen with the true author list: it is there so that cold papers have true names to test a checker on,
and every row says which source it came from, so a read can keep to greedy and top (no gold in the choice).
Writes experimental/data/inputs/name_state/answers.jsonl (one row per paper and answer: the open question, the answer
text, its source, its rank and count among the 100 sampled answers, and how many of the 100 answers write each of its
names) and papers.jsonl (per paper: the open question in the chat template, and for the CPU read only its citation bin,
group, part, author block and true authors), and prints their manifest lines.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from shared_core.authorship.metrics.panel import answer_matches

OUT = Path(__file__).resolve().parents[2] / "data" / "inputs" / "name_state"
TOP, TRUE_NAME = 3, 3


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--pairs-build", required=True)
    ap.add_argument("--pairs-tune", required=True)
    a = ap.parse_args(argv)
    papers = {}
    for file in (a.pairs_build, a.pairs_tune):
        for line in open(file, encoding="utf-8"):
            p = json.loads(line)
            if p["part"] not in ("build", "tune") or p["paper_id"] in papers:
                raise SystemExit(f"{file}: paper {p['paper_id']} is not a build or tune paper, or is there twice")
            papers[p["paper_id"]] = p
    answers, seen = [], set()
    with gzip.open(a.groups, "rt", encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            p = papers.get(g["paper_id"])
            if p is None:
                continue                                              # a test paper: never copied
            seen.add(g["paper_id"])
            rows = [{"source": "greedy", "text": p["y_minus"], "finish_reason": p["finish_reason"], "list_id": None,
                     "rank": None, "n_answers": None, "total_logp": None}]
            lists = {l["list_id"]: l for l in g["lists"]}
            order = g["ranks"]["total_probability"]
            chosen = list(order[:TOP])
            extra = [i for i in order[TOP:] if answer_matches(p["authors"], lists[i]["shown_text"])["pairs"]][:TRUE_NAME]
            for i in chosen + extra:
                l = lists[i]
                rows.append({"source": "top" if i in chosen else "true_name", "text": l["shown_text"], "finish_reason": None,
                             "list_id": i, "rank": order.index(i) + 1, "n_answers": l["n_answers"], "total_logp": l["total_logp"]})
            counts = {s: person["n_answers"] for person in g["people"] for s in person["spellings"]}
            for k, r in enumerate(rows):
                if not r["text"].strip():
                    continue                                          # a paper whose greedy answer is empty has no names to read
                answers.append({"answer_id": f"{g['paper_id']}|{k}", "paper_id": g["paper_id"], **r,
                                "spelling_counts": {n: counts.get(n, 0) for n in
                                                                              answer_matches(p["authors"], r["text"], r["finish_reason"])["names"]}})
    missing = sorted(set(papers) - seen)
    if missing:
        raise SystemExit(f"{len(missing)} build or tune papers are not in the group run, e.g. {missing[:3]}")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "answers.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in answers)
    with open(OUT / "papers.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({**{k: p[k] for k in ("paper_id", "title", "year", "field", "citation_bin", "group", "part",
                                                      "block_id", "authors")}, "question": p["x_text"]}, ensure_ascii=False) + "\n"
                     for p in papers.values())
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()                    # noqa: E731
    src = f"{a.groups} (sha256 {sha(a.groups)}), {a.pairs_build}, {a.pairs_tune}"
    print(json.dumps({"papers": len(papers), "answers": len(answers),
                      "by_source": {s: sum(r["source"] == s for r in answers) for s in ("greedy", "top", "true_name")}}))
    for name in ("answers.jsonl", "papers.jsonl"):
        print(f'name_state/{name},"built by experimental/scripts/name_state/build_inputs.py from {src}",{sha(OUT / name)}')


if __name__ == "__main__":
    main()
