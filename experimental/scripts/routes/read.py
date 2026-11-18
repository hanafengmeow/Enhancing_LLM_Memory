"""Read a routes run against the true authors on the CPU (experimental/src/experimental/routes/endpoints.py):

    python experimental/scripts/routes/read.py --run routes/<run id>

Writes data/runs/routes/<run id>-read/: papers.csv (one row per paper, arm and selector), summary.csv (per arm and
selector: papers; coverage, strict coverage, construction, novelty, the donor null and the tokens of the pool; the
returned answer's M, strict M, H and names against greedy with bootstrap intervals over author blocks; papers rescued
(greedy M = 0, returned M > 0) and lost; among covered papers, the share whose returned answer names a true author
against the share of the pool's distinct answers that do), judge.csv (the diagnostic per question size), direct.csv (starts minus ordinary at each pool size, paired), run.json.
No threshold; exploratory.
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

from experimental.routes.endpoints import SELECTORS, paper_rows

EXPERIMENT, STUDY = "experimental", "routes"
BANDS = {"<=32": ("0-2", "3-4", "5-8", "9-16", "17-32"), "33-512": ("33-64", "65-128", "129-256", "257-512")}


def band_of(citation_bin: str) -> str:
    return next((b for b, bins in BANDS.items() if citation_bin in bins), ">512")


def write_csv(file: Path, rows: list[dict]) -> None:
    with open(file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(rows: list[dict], n_boot: int, seed: int, level: float) -> list[dict]:
    out = []
    groups = {"all": rows, **{b: [x for x in rows if band_of(x["citation_bin"]) == b] for b in (*BANDS, ">512")}}
    for band, grows in groups.items():
        out += summarize_group(band, grows, n_boot, seed, level)
    return out


def summarize_group(band: str, rows: list[dict], n_boot: int, seed: int, level: float) -> list[dict]:
    out = []
    for arm in sorted({x["arm"] for x in rows}):
        for sel in SELECTORS:
            r = [x for x in rows if x["arm"] == arm and x["selector"] == sel]
            if not r:
                continue
            blocks = [x["block_id"] for x in r]
            row = {"band": band, "arm": arm, "selector": sel, "papers": len(r)}
            for k in ("covered", "covered_strict", "pool_true", "construction", "novel", "donor_true", "donor_any",
                      "donor_true_sens", "donor_any_sens", "tokens", "distinct"):
                row[k] = float(np.nanmean([x[k] for x in r]))
            for k in ("d_m", "d_m_strict", "d_h", "d_names"):
                d = np.array([x[k] for x in r], dtype=float)
                lo, hi = bootstrap_ci(d, n_boot, seed, level, blocks)
                row.update({k: d.mean(), f"{k}_low": lo, f"{k}_high": hi})
            row["recovered_ids"] = sum(x["recovered"] for x in r)
            row["lost_ids"] = sum(x["lost_ids"] for x in r)
            row["rescued"] = sum(x["greedy_m"] == 0 and x["m"] > 0 for x in r)
            row["lost"] = sum(x["greedy_m"] > 0 and x["m"] == 0 for x in r)
            cov = [x for x in r if x["covered"]]
            row["covered_papers"] = len(cov)
            row["returned_true_if_covered"] = float(np.mean([x["m"] > 0 for x in cov])) if cov else float("nan")
            row["pool_share_true_if_covered"] = float(np.mean([x["share_answers_with_true"] for x in cov])) if cov else float("nan")
            vis = [x for x in r if x["visible_covered"]]
            row["visible_covered_papers"] = len(vis)
            row["returned_true_if_visible"] = float(np.mean([x["m"] > 0 for x in vis])) if vis else float("nan")
            out.append(row)
    return out


def direct_table(rows: list[dict], n_boot: int, seed: int, level: float) -> list[dict]:
    """starts@k minus ordinary@k (or starts minus ordinary), paired on the papers both have, per band and selector: the
    pool's coverage (broad, strict) and the returned answer's M, strict M, H, names, recovered and lost identities, with
    bootstrap intervals over author blocks (the comparison the all-bins run is for; Codex, 2026-11-17)."""
    by = {(x["paper_id"], x["arm"], x["selector"]): x for x in rows}
    pairs = sorted({(x["arm"], x["arm"].replace("starts", "ordinary", 1)) for x in rows if x["arm"].startswith("starts")})
    out = []
    for band in ("all", *BANDS, ">512"):
        for s_arm, o_arm in pairs:
            for sel in SELECTORS:
                common = [pid for (pid, arm, se) in by if arm == s_arm and se == sel and (pid, o_arm, sel) in by
                          and (band == "all" or band_of(by[(pid, arm, se)]["citation_bin"]) == band)]
                if not common:
                    continue
                blocks = [by[(pid, s_arm, sel)]["block_id"] for pid in common]
                row = {"band": band, "comparison": f"{s_arm} - {o_arm}", "selector": sel, "papers": len(common)}
                for k in ("covered", "covered_strict", "m", "m_strict", "h", "names", "recovered", "lost_ids"):
                    d = np.array([by[(pid, s_arm, sel)][k] - by[(pid, o_arm, sel)][k] for pid in common], dtype=float)
                    lo, hi = bootstrap_ci(d, n_boot, seed, level, blocks)
                    row.update({f"d_{k}": d.mean(), f"d_{k}_low": lo, f"d_{k}_high": hi})
                out.append(row)
    return out


def judge_table(judged: list[dict]) -> list[dict]:
    out = []
    for size in ("two", "eight"):
        r = [j for j in judged if j["question"] == size]
        if not r:
            continue
        gold = [j["labels"].index("gold") for j in r]
        out.append({"question": size, "papers": len(r), "options_mean": float(np.mean([len(j["labels"]) for j in r])),
                    "chance": float(np.mean([1 / len(j["labels"]) for j in r])),
                    "p_gold": float(np.mean([j["probs"][g] for j, g in zip(r, gold)])),
                    "chose_gold": float(np.mean([j["chosen"] == g for j, g in zip(r, gold)])),
                    "gold_in_every_order": float(np.mean([all(c == g for c in j["order_choices"]) for j, g in zip(r, gold)])),
                    "chose_greedy": float(np.mean([j["labels"][j["chosen"]] == "greedy" for j in r])),
                    "same_choice_every_order": float(np.mean([len(set(j["order_choices"])) == 1 for j in r])),
                    "letter_mass": float(np.mean([np.mean(j["mass"]) for j in r]))})
    return out


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="routes/<run id>")
    ap.add_argument("--suffix", default="-read", help="the read run's tag suffix (a second read of the same run: another)")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    src = resolve_run(a.run)
    if not is_finished(src):
        raise RunConfigError(f"{a.run} is not complete")
    cfg = read_run_card(src)["settings"]
    ev = load_config()["evaluate"]
    inputs = path("data") / "inputs"
    papers = {p["paper_id"]: p for p in read_jsonl(inputs / cfg["papers"])}
    donor_pool = [{"paper_id": d["paper_id"], "field": d["field"], "citation_bin": d["citation_bin"],
                   "block_id": d["block_id"], "authors": d["authors"]} for d in read_jsonl(inputs / cfg["donor_papers"])]
    cands, answers, choices = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    for c in iter_jsonl_resume(src / "candidates.jsonl"):
        cands[c["paper_id"]][c["arm"]].append(c)
    for x in iter_jsonl_resume(src / "answers.jsonl"):
        if x["arm"] != "greedy":
            answers[x["paper_id"]][x["arm"]].append(x)
    for c in iter_jsonl_resume(src / "choices.jsonl"):
        choices[c["paper_id"]][c["arm"]] = c
    judged = list(iter_jsonl_resume(src / "judge.jsonl"))
    arm_names = sorted({arm for pid in cands for arm in cands[pid]})
    if set(cands) - set(papers) or any(set(cands[pid]) != set(arm_names) for pid in cands) or len(cands) != cfg["n_papers"]:
        raise RunConfigError(f"{a.run}: its candidates do not cover every paper and arm of its cohort")
    settings = {"run": run_ref(src), "n_bootstrap": ev["n_bootstrap"], "ci_level": ev["ci_level"], "seed": cfg["seed"],
                "donor_papers": cfg["donor_papers"], "n_donors": cfg["n_donors"]}
    out = new_run_dir(STUDY, cfg["model"], src.name.split("_", 2)[2] + a.suffix, date=src.name.split("_", 1)[0])
    check_settings(out, settings)
    write_run_card(out, status=STARTED, settings=settings, upstream_runs=[run_ref(src)])
    rows = []
    choice_ks = cfg.get("choice_ks", [cfg["n_ordinary"]])          # runs before 5c4f71a asked a choice of every pool
    for pid in cands:
        asked = {arm: len(cands[pid][arm]) in choice_ks for arm in arm_names}
        rows += paper_rows(papers[pid], {arm: cands[pid][arm] for arm in arm_names}, {arm: answers[pid][arm] for arm in arm_names},
                           choices[pid], donor_pool, cfg["n_donors"], cfg["seed"], asked)
    write_csv(out / "papers.csv", rows)
    summary = summarize(rows, ev["n_bootstrap"], cfg["seed"], ev["ci_level"])
    write_csv(out / "summary.csv", summary)
    direct = direct_table(rows, ev["n_bootstrap"], cfg["seed"], ev["ci_level"])
    if direct:
        write_csv(out / "direct.csv", direct)
    jt = judge_table(judged)
    if jt:
        write_csv(out / "judge.csv", jt)
    write_run_card(out, written={"papers": len(cands), "rows": len(rows), "judge": len(judged)})
    write_run_card(out, status=COMPLETE)
    print(json.dumps({"run": str(out), "papers": len(cands)}))
    return out

if __name__ == "__main__":
    main()
