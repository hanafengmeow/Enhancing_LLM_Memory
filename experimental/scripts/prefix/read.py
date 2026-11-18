"""Study prefix, the read against the true authors on the CPU:

    python experimental/scripts/prefix/read.py --run prefix/<run id>

For each question and arm (pool: the initial pool alone; score, novelty, random: the pool plus that policy's m
continued prefixes; ordinary: the pool plus the equal-cost ordinary samples):
  new        true identities the arm's additions name that the initial pool does not (the generation outcome)
  final      the answer the fixed final selector returns from the pool plus the additions (the distinct answer with the
             highest forward sum, ties first written): M, strict M, H, names; identities recovered and lost against
             greedy; how many of the "new" identities it delivers
  cost       the arm's generation tokens (prompt + new, the run's costs.jsonl); select_tokens, the final selector's
             scoring of the arm's additions, apart (the ordinary arm adds more candidates, so it pays more there)
An audit row per band: ordinary questions short of the budget and the median gap, the ordinary arm's overshoot, how
often the novelty rule changed the score rule's choice, and the random policy's unbanked cost (a counterfactual proxy:
the same 8 starts through the same two-stage generation, not an arm of its own).
Writes data/runs/prefix/<run id>-read/: questions.csv, prefixes.csv (the chosen prefixes' first-name match, per
policy), summary.csv (per band and arm, and paired comparisons with author-block intervals), run.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from shared_core.common.config import load_config, path, use_experiment
from shared_core.common.files import iter_jsonl_resume, read_jsonl
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, is_finished, new_run_dir,
                                     read_run_card, resolve_run, run_ref, write_run_card)
from shared_core.stats.paired import bootstrap_ci

from experimental.prefix.allocate import POLICIES
from experimental.routes.endpoints import matched
from experimental.routes.selectors import distinct

ARMS = ("pool", *POLICIES, "ordinary")
COMPARISONS = (("score", "random"), ("novelty", "score"), ("novelty", "random"), ("score", "ordinary"),
               ("novelty", "ordinary"), ("random", "ordinary"), ("score", "pool"), ("ordinary", "pool"))
OUTCOMES = ("new", "new_any", "m", "m_strict", "h", "names", "recovered", "lost_ids", "delivered", "cost", "select_tokens")
BANDS = {"<=32": ("0-2", "3-4", "5-8", "9-16", "17-32"), "33-512": ("33-64", "65-128", "129-256", "257-512")}


def band_of(b: str) -> str:
    return next((k for k, v in BANDS.items() if b in v), ">512")


def write_csv(file: Path, rows: list[dict]) -> None:
    with open(file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def final_answer(cands: list[dict], score: dict) -> dict:
    """The distinct answer with the highest forward sum (ties: first written)."""
    ds = distinct(cands)
    if not ds:
        return {"text": "", "finish_reason": "stop"}
    return max(enumerate(ds), key=lambda kv: (score[kv[1]["text"]], -kv[0]))[1]


def truth(gold: list[str], cands: list[dict]) -> set:
    out = set()
    for c in cands:
        out |= matched(gold, c["text"], c["finish_reason"])["true"]
    return out


def question_rows(paper: dict, pool: list[dict], adds: dict[str, list[dict]], score: dict, tokens: dict,
                  cost: dict) -> list[dict]:
    gold = paper["gold"]["authors"]
    g = matched(gold, paper["greedy_text"], paper["greedy_finish"])["true"]
    pool_true = truth(gold, pool)
    rows = []
    for arm in ARMS:
        extra = adds.get(arm, [])
        new = truth(gold, extra) - pool_true
        f = final_answer(pool + extra, score)
        fm = matched(gold, f["text"], f["finish_reason"])
        rows.append({"paper_id": paper["paper_id"], "band": band_of(paper["citation_bin"]), "block_id": paper["block_id"],
                     "arm": arm, "added": len(extra), "new": len(new), "new_any": int(bool(new)),
                     "m": len(fm["true"]), "m_strict": len(fm["strict"]), "h": fm["h"], "names": fm["names"],
                     "recovered": len(fm["true"] - g), "lost_ids": len(g - fm["true"]), "delivered": len(fm["true"] & new),
                     "cost": cost.get(arm, 0),
                     "select_tokens": sum(tokens[t] for t in {c["text"] for c in extra})})
    return rows


def summarize(qrows: list[dict], costs: dict, n_boot: int, seed: int, level: float) -> list[dict]:
    by = defaultdict(dict)
    for r in qrows:
        by[r["paper_id"]][r["arm"]] = r
    out = []
    for band in ("all", *BANDS, ">512"):
        ids = [pid for pid, v in by.items() if band in ("all", v["pool"]["band"])]
        if not ids:
            continue
        blocks = [by[pid]["pool"]["block_id"] for pid in ids]
        cs = [costs[pid] for pid in ids]                 # the audit: is the ordinary arm at budget, does novelty act
        out.append({"band": band, "kind": "audit", "arm": "", "questions": len(ids),
                    "ordinary_short": sum(c["ordinary_short"] for c in cs),
                    "ordinary_gap_median": float(np.median([c["ordinary_gap"] for c in cs])),
                    "ordinary_overshoot_mean": float(np.mean([c["ordinary"] - c["score"] for c in cs])),
                    "unseen_mean": float(np.mean([c["unseen"] for c in cs])),
                    "novelty_changed_mean": float(np.mean([c["novelty_changed"] for c in cs])),
                    "novelty_changed_share": float(np.mean([c["novelty_changed"] > 0 for c in cs])),
                    "random_unbanked_proxy_mean": float(np.mean([c["random_unbanked_proxy"] for c in cs]))})
        for arm in ARMS:
            row = {"band": band, "kind": "arm", "arm": arm, "questions": len(ids)}
            for k in OUTCOMES:
                row[f"{k}_total"] = float(sum(by[pid][arm][k] for pid in ids))
            row["cost_mean"] = row["cost_total"] / len(ids)
            out.append(row)
        for a, b in COMPARISONS:
            row = {"band": band, "kind": "paired", "arm": f"{a} - {b}", "questions": len(ids)}
            for k in OUTCOMES:
                d = np.array([by[pid][a][k] - by[pid][b][k] for pid in ids], dtype=float)
                row[f"d_{k}"] = float(d.mean())
                row[f"d_{k}_low"], row[f"d_{k}_high"] = bootstrap_ci(d, n_boot, seed, level, blocks)
            out.append(row)
    return out


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="prefix/<run id>")
    a = ap.parse_args(argv)
    use_experiment("experimental")
    src = resolve_run(a.run)
    if not is_finished(src):
        raise RunConfigError(f"{a.run} is not complete")
    cfg = read_run_card(src)["settings"]
    ev = load_config()["evaluate"]
    papers = {p["paper_id"]: p for p in read_jsonl(path("data") / "inputs" / cfg["papers"])}
    pool_src = resolve_run(cfg["pool_run"])
    pools = defaultdict(list)
    for c in iter_jsonl_resume(pool_src / "candidates.jsonl"):
        if c["arm"] == cfg["pool_arm"]:
            pools[c["paper_id"]].append(c)
    adds = defaultdict(lambda: defaultdict(list))
    for r in iter_jsonl_resume(src / "additions.jsonl"):
        adds[r["paper_id"]][r["policy"]].append(r)
    for r in iter_jsonl_resume(src / "ordinary.jsonl"):
        adds[r["paper_id"]]["ordinary"].append(r)
    scores, tokens = defaultdict(dict), defaultdict(dict)
    for r in iter_jsonl_resume(src / "scores.jsonl"):
        scores[r["paper_id"]][r["text"]] = r["forward_sum"]
        tokens[r["paper_id"]][r["text"]] = r["tokens"]
    costs = {r["paper_id"]: r for r in iter_jsonl_resume(src / "costs.jsonl")}
    if len(costs) != cfg["n_papers"]:
        raise RunConfigError(f"{a.run}: costs for {len(costs)} questions, {cfg['n_papers']} expected")
    settings = {"run": run_ref(src), "n_bootstrap": ev["n_bootstrap"], "ci_level": ev["ci_level"], "seed": cfg["seed"]}
    out = new_run_dir("prefix", cfg["model"], src.name.split("_", 2)[2] + "-read", date=src.name.split("_", 1)[0])
    check_settings(out, settings)
    write_run_card(out, status=STARTED, settings=settings, upstream_runs=[run_ref(src), run_ref(pool_src)])
    qrows, prefix_rows = [], []
    for pid in sorted(costs):
        p = papers[pid]
        pool = sorted(pools[pid], key=lambda c: c["candidate"])
        qrows += question_rows(p, pool, adds[pid], scores[pid], tokens[pid], costs[pid])
    gold = {pid: papers[pid]["gold"]["authors"] for pid in costs}
    for r in iter_jsonl_resume(src / "bank.jsonl"):
        hit = bool(matched(gold[r["paper_id"]], r["prefix"], "stop")["true"]) if r["paper_id"] in gold else False
        prefix_rows.append({"paper_id": r["paper_id"], "bank_index": r["bank_index"], "eligible": r["eligible"],
                            "rank": r["rank"], "action": r["action"], "forward_mean": r["forward_mean"],
                            "first_key": r["first_key"], "chosen_by": "+".join(r["chosen_by"]), "first_name_true": int(hit)})
    write_csv(out / "questions.csv", qrows)
    write_csv(out / "prefixes.csv", prefix_rows)
    summary = summarize(qrows, costs, ev["n_bootstrap"], cfg["seed"], ev["ci_level"])
    write_csv(out / "summary.csv", summary)
    write_run_card(out, written={"questions": len(costs), "rows": len(qrows), "prefixes": len(prefix_rows), "summary": len(summary)})
    write_run_card(out, status=COMPLETE)
    print(json.dumps({"run": str(out), "questions": len(costs)}))
    return out


if __name__ == "__main__":
    main()
