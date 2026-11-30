"""Study conditioned, the read against the true authors on the CPU:

    python experimental/scripts/conditioned/read.py --run conditioned/<the generate run>

Scores every generated answer with the project's panel (M, strict M = L1-L3, H, U, names) and writes
data/runs/conditioned/<that run's id>-read/: papers.csv (one row per paper and setting) and summary.csv. For each
comparison, a paired difference per paper with a bootstrap interval over author blocks, for M, strict M, H and names,
plus rescued (M 0 -> > 0) and lost papers, and recovered and lost true authors counted per author
(identities.csv lists them, stratum all). The comparisons are: map - constant (the pilot's question), each push -
base, map - map_shuffled, map - map_matched, map_matched - map_shuffled (the donor direction rescaled to the paper's
own push length against the donor's own length: with map - map_matched it sums to map - map_shuffled), map -
map_random, constant - constant_random, map - constant_scaled (the map against the constant's direction at the map's
length), constant_scaled - constant. Strata: all known tune
papers, the cold ones (bins 0-2 to 17-32), the 176-paper panel shared with routes, each also without the papers whose
field-free author keys appear among the known build papers. Per-paper metrics with paired intervals also include
recall M/(M+U) (`recall`, the panel's info; macro: the mean of per-paper values) and Jaccard 1 - HR2 = M/(M+U+H)
(`jaccard`; fewer made-up names raise it with M fixed, so it is not recall). Pooled recall and precision
(`recall_pooled_*`, `precision_pooled_*`: summed M over summed M+U or M+H; micro) are reported beside them.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from shared_core.authorship.metrics.panel import answer_matches, copies
from shared_core.authorship.names import author_keys
from shared_core.common.config import load_config, path, use_experiment
from shared_core.common.files import iter_jsonl_resume, read_jsonl
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, is_finished, new_run_dir,
                                     read_run_card, resolve_run, run_ref, write_run_card)
from shared_core.stats.paired import bootstrap_ci

from experimental.conditioned.reading import identity_changes

STUDY = "conditioned"
COLD = ("0-2", "3-4", "5-8", "9-16", "17-32")
COMPARISONS = (("map", "constant"), ("map", "base"), ("constant", "base"), ("map", "map_shuffled"),
               ("map", "map_matched"), ("map_matched", "map_shuffled"), ("map", "map_random"), ("constant", "constant_random"),
               ("map", "constant_scaled"), ("constant_scaled", "constant"))
METRICS = ("m", "m_strict", "h", "names", "recall", "jaccard")


def authors(p: dict) -> list[str]:
    a = p["authors"]
    return list(a) if isinstance(a, list) else list(ast.literal_eval(a))


def score(gold: list[str], text: str, finish: str | None) -> dict:
    """``true``: the true authors the answer names, each a (true author, copy) pair of the panel's ``copies``, so that
    a true list holding the same string twice counts each copy and len(true) is m."""
    m = answer_matches(gold, text, finish)
    return {"m": len(m["pairs"]), "m_strict": sum(l <= 3 for l in m["levels"]), "h": len(m["hallucinated"]),
            "u": len(m["unretrieved"]), "names": len(m["names"]), "true": set(copies(t for _, t in m["pairs"]))}


def names_of(true) -> list[str]:
    """The author strings of (true author, copy) pairs, sorted (a duplicated author is written once per copy)."""
    return [t for t, _ in sorted(true)]


def paper_row(r: dict, p: dict, s: dict) -> dict:
    """One row of papers.csv: a generated row ``r`` of paper ``p`` with its score ``s``; ``matched`` holds the true
    authors named as their strings, a duplicated one once per copy."""
    return {"paper_id": r["paper_id"], "setting": r["setting"], "citation_bin": p["citation_bin"],
            "block_id": p["block_id"], **{k: v for k, v in s.items() if k != "true"},
            "matched": "; ".join(names_of(s["true"])), "n_tokens": r["n_tokens"], "push_norm": r["push_norm"]}


def with_rates(s: dict) -> dict:
    """Per-paper recall M/(M+U) and Jaccard M/(M+U+H); a paper with no true author is refused, not scored 0."""
    g = s["m"] + s["u"]
    if g == 0:
        raise ValueError("a paper with no true author")
    return {**s, "recall": s["m"] / g, "jaccard": s["m"] / (g + s["h"])}


def write_csv(file: Path, rows: list[dict]) -> None:
    with open(file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(table: dict, papers: dict, strata: dict, n_boot: int, seed: int, level: float) -> tuple[list[dict], list[dict]]:
    out, identities = [], []
    for sname, ids in strata.items():
        for a, b in COMPARISONS:
            both = [pid for pid in ids if a in table[pid] and b in table[pid]]
            if not both:
                continue
            blocks = [papers[pid]["block_id"] for pid in both]
            row = {"stratum": sname, "comparison": f"{a} - {b}", "a": a, "b": b, "papers": len(both)}
            for k in METRICS:
                d = np.array([table[pid][a][k] - table[pid][b][k] for pid in both], dtype=float)
                lo, hi = bootstrap_ci(d, n_boot, seed, level, blocks)
                row.update({f"{k}_a": float(np.mean([table[pid][a][k] for pid in both])),
                            f"{k}_b": float(np.mean([table[pid][b][k] for pid in both])),
                            f"d_{k}": float(d.mean()), f"d_{k}_low": lo, f"d_{k}_high": hi})
            for tag, side in (("a", a), ("b", b)):
                m = sum(table[pid][side]["m"] for pid in both)
                row[f"recall_pooled_{tag}"] = m / max(1, m + sum(table[pid][side]["u"] for pid in both))
                row[f"precision_pooled_{tag}"] = m / max(1, m + sum(table[pid][side]["h"] for pid in both))
            row["rescued"] = sum(table[pid][b]["m"] == 0 and table[pid][a]["m"] > 0 for pid in both)
            row["lost"] = sum(table[pid][b]["m"] > 0 and table[pid][a]["m"] == 0 for pid in both)
            totals, changed = identity_changes(table, both, a, b)
            row.update(totals)
            if sname == "all":
                identities += [{"comparison": f"{a} - {b}", "citation_bin": papers[r["paper_id"]]["citation_bin"], **r,
                                "author": names_of([r["author"]])[0]} for r in changed]
            out.append(row)
    return out, identities


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    use_experiment("experimental")
    src = resolve_run(a.run)
    if not is_finished(src):
        raise RunConfigError(f"{a.run} is not complete")
    cfg = read_run_card(src)["settings"]
    ev = load_config()["evaluate"]
    inputs = path("data") / "inputs"
    papers = {p["paper_id"]: p for p in read_jsonl(inputs / cfg["eval_pairs"]) if p["group"] == cfg["group"]}
    build = set().union(*[author_keys(p["authors"]) for p in read_jsonl(inputs / "name_state" / "papers.jsonl")
                          if p["part"] == "build" and p["group"] == cfg["group"]])
    panel = {p["paper_id"] for p in read_jsonl(inputs / "routes" / "papers_v2.jsonl")}
    table, rows = defaultdict(dict), []
    for r in iter_jsonl_resume(src / "rows.jsonl"):
        p = papers[r["paper_id"]]
        s = with_rates(score(authors(p), r["text"], r["finish_reason"]))
        table[r["paper_id"]][r["setting"]] = s
        rows.append(paper_row(r, p, s))
    ids = sorted(table)
    shared = {pid for pid in ids if author_keys(authors(papers[pid])) & build}
    strata = {"all": ids, "cold": [i for i in ids if papers[i]["citation_bin"] in COLD], "panel176": [i for i in ids if i in panel]}
    strata.update({f"{k} without build keys": [i for i in v if i not in shared] for k, v in list(strata.items())})
    settings = {"run": run_ref(src), "n_bootstrap": ev["n_bootstrap"], "ci_level": ev["ci_level"], "seed": cfg["seed"],
                "papers": len(ids), "papers_sharing_build_keys": len(shared)}
    out = new_run_dir(STUDY, cfg["model"], src.name.split("_", 2)[2] + "-read", date=src.name.split("_", 1)[0])
    check_settings(out, settings)
    write_run_card(out, status=STARTED, settings=settings, upstream_runs=[run_ref(src)])
    write_csv(out / "papers.csv", rows)
    summary, identities = summarize(table, papers, strata, ev["n_bootstrap"], cfg["seed"], ev["ci_level"])
    write_csv(out / "summary.csv", summary)
    if identities:
        write_csv(out / "identities.csv", identities)
    write_run_card(out, written={"rows": len(rows), "summary": len(summary), "identities": len(identities)})
    write_run_card(out, status=COMPLETE)
    print(json.dumps({"run": str(out), "papers": len(ids)}))
    return out


if __name__ == "__main__":
    main()
