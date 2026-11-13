"""Read a reverse_score run on the CPU (study reverse_score, its README.md):

    python experimental/scripts/reverse_score/read.py --run reverse_score/<run id>

For every paper it puts side by side the forward difference BiPO already measured and the reverse differences of the
run, under the paper's own title and under its control titles, and writes a run of its own,
data/runs/reverse_score/<run id>-read/: papers.csv (one row per paper), summary.csv (one row per group of papers and
quantity: n, mean, median, share above 0, a bootstrap interval of the mean over author blocks), cross.csv (papers
counted by which of forward and the title-specific reverse part favours the true list), run.json.

    D_F        = F(gold) - F(greedy)                      summed log p of the answer after the open question (BiPO, epoch 0)
    D_F_tok    = F(gold)/n_gold - F(greedy)/n_greedy      per answer token (the end-of-turn token counted)
    D_R        = R_own(gold) - R_own(greedy)              summed log p of the paper's own title (the same tokens on both sides)
    D_R_ctrl   = mean over control titles of R_c(gold) - R_c(greedy)
    specific   = D_R - D_R_ctrl                           what the true list adds for THIS title beyond other titles
    *_tok      = the same per title token (a control title has another length than the own one)

No threshold is applied and nothing is called a pass: an exploratory read (research.md).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from shared_core.common.config import load_config, use_experiment
from shared_core.common.files import read_jsonl, stored_path
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, is_finished, new_run_dir,
                                     read_run_card, resolve_run, run_ref, write_run_card)

from experimental.reverse_score import inputs
from experimental.reverse_score.reading import cross, paper_table, summarize

EXPERIMENT, STUDY = "experimental", "reverse_score"


def write_csv(file: Path, rows: list[dict]) -> None:
    with open(file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the scored run: reverse_score/<run id>")
    ap.add_argument("--keep-same-block", action="store_true", help="keep control titles of the paper's own author block")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    src = resolve_run(a.run)
    card = read_run_card(src)
    if not is_finished(src):
        raise RunConfigError(f"{a.run} is not complete")
    cfg = card["settings"]
    ev = load_config()["evaluate"]
    settings = {"run": run_ref(src), "drop_same_block": not a.keep_same_block, "n_bootstrap": ev["n_bootstrap"],
                "ci_level": ev["ci_level"], "seed": cfg["seed"]}
    out = new_run_dir(STUDY, cfg["model"], src.name.split("_", 2)[2] + ("-read" if not a.keep_same_block else "-read-all-controls"),
                      date=src.name.split("_", 1)[0])
    check_settings(out, settings)
    write_run_card(out, status=STARTED, settings=settings, upstream_runs=[run_ref(src)])
    table = paper_table(inputs.load_pairs(cfg), read_jsonl(stored_path(src / "rows.jsonl")), settings["drop_same_block"])
    write_csv(out / "papers.csv", table)
    write_csv(out / "summary.csv", summarize(table, ev["n_bootstrap"], cfg["seed"], ev["ci_level"]))
    write_csv(out / "cross.csv", cross(table))
    write_run_card(out, written={"papers": len(table)})
    write_run_card(out, status=COMPLETE)
    print(json.dumps({"run": str(out), "papers": len(table)}))
    return out


if __name__ == "__main__":
    main()
