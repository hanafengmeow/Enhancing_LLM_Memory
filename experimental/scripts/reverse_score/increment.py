"""Pilot 1: does the reverse score add held-out value beyond the forward score and the lists' lengths? CPU:

    python experimental/scripts/reverse_score/increment.py [--exp reverse_increment.yaml]

Reads the papers.csv of the read run named in the experiment file (experimental/src/experimental/reverse_score/
increment.py says how the two models are fit and scored) and writes data/runs/reverse_score/<that run's date>_<model>_
<its tag>-increment/: papers.csv (per paper: fold, both models' held-out scores, rightness, log loss), summary.csv (all,
cold, warm: papers, the share right and the mean log loss of each model, the differences with a bootstrap interval over
author blocks), run.json. No threshold; exploratory.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from shared_core.common.config import check_keys, load_config, path, use_experiment
from shared_core.common.files import read_jsonl
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, experiment_entry, file_entry,
                                     is_finished, new_run_dir, resolve_run, run_ref, write_run_card)
from shared_core.stats.paired import bootstrap_ci

from experimental.reverse_score.increment import BASELINE, TOKENS, compare, usable

EXPERIMENT, STUDY = "experimental", "reverse_score"
KEYS = ("model", "read_run", "folds", "l2", "iters", "seed", "cold_bins", "token_lengths", "pairs", "tag_suffix")
FOLDER = Path(__file__).resolve().parents[2]


def write_csv(file: Path, rows: list[dict]) -> None:
    with open(file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(table: list[dict], cold_bins, n_boot: int, seed: int, level: float) -> list[dict]:
    cold = [r for r in table if r["citation_bin"] in cold_bins]
    groups = {"all": table, "cold": cold, "warm": [r for r in table if r["citation_bin"] not in cold_bins],
              "all, equal names": [r for r in table if r["equal_names"]],
              "cold, equal names": [r for r in cold if r["equal_names"]]}
    out = []
    for name, rows in groups.items():
        if not rows:
            continue
        blocks = [r["block_id"] for r in rows]
        row = {"group": name, "papers": len(rows)}
        for what in ("right", "loss"):
            a = np.array([r[f"{what}_base"] for r in rows])
            b = np.array([r[f"{what}_rev"] for r in rows])
            lo, hi = bootstrap_ci(b - a, n_boot, seed, level, blocks)
            row.update({f"{what}_base": a.mean(), f"{what}_rev": b.mean(), f"{what}_diff": (b - a).mean(),
                        f"{what}_diff_low": lo, f"{what}_diff_high": hi})
        out.append(row)
    return out


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="reverse_increment.yaml", help="experiment file: a path, or a name in experimental/config/")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    exp_file = Path(a.exp) if Path(a.exp).exists() else FOLDER / "config" / a.exp
    cfg = check_keys(yaml.safe_load(exp_file.read_text(encoding="utf-8")), KEYS, str(exp_file))
    if any(k not in cfg for k in KEYS):
        raise RunConfigError(f"{exp_file} lacks {[k for k in KEYS if k not in cfg]}")
    src = resolve_run(cfg["read_run"])
    if not is_finished(src) or not (src / "papers.csv").exists():
        raise RunConfigError(f"{cfg['read_run']} is not complete or has no papers.csv here (fetch it first)")
    ev = load_config()["evaluate"]
    with open(src / "papers.csv", encoding="utf-8") as f:
        source = list(csv.DictReader(f))
    inputs = []
    if cfg["token_lengths"]:                             # answer token counts of the pair, from the pairs file
        pairs_file = path("data") / "inputs" / cfg["pairs"]
        inputs.append(file_entry(pairs_file))
        n = {p["paper_id"]: p for p in read_jsonl(pairs_file)}
        for r in source:
            p = n[r["paper_id"]]
            r["n_tokens_gold"], r["n_tokens_greedy"] = p["n_tokens_y_plus_rewritten"], p["n_tokens_y_minus_rewritten"]
    baseline = (*BASELINE, *TOKENS) if cfg["token_lengths"] else BASELINE
    rows, dropped = usable(source, baseline)
    if not rows:
        raise RunConfigError("no paper has every feature")
    settings = {**{k: cfg[k] for k in KEYS}, "read_run": run_ref(src), "n_bootstrap": ev["n_bootstrap"],
                "ci_level": ev["ci_level"], "papers": len(rows), "papers_dropped": dropped}
    out = new_run_dir(STUDY, cfg["model"], src.name.split("_", 2)[2] + cfg["tag_suffix"],
                      date=src.name.split("_", 1)[0])
    check_settings(out, settings)
    write_run_card(out, status=STARTED, settings=settings, **experiment_entry(exp_file),
                   inputs=[file_entry(src / "papers.csv"), *inputs], upstream_runs=[run_ref(src)])
    table = compare(rows, cfg["folds"], cfg["l2"], cfg["iters"], cfg["seed"], baseline)
    write_csv(out / "papers.csv", table)
    summary = summarize(table, set(cfg["cold_bins"]), ev["n_bootstrap"], cfg["seed"], ev["ci_level"])
    write_csv(out / "summary.csv", summary)
    write_run_card(out, written={"papers": len(table), "dropped": dropped})
    write_run_card(out, status=COMPLETE)
    print(json.dumps({"run": str(out), "summary": summary}, default=float))
    return out


if __name__ == "__main__":
    main()
