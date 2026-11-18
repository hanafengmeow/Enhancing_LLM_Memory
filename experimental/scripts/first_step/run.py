"""Study first_step, prediction 1 on stored outputs (CPU):

    python experimental/scripts/first_step/run.py [--exp first_step.yaml]

Compares, paper by paper, a reference answer with an intervened one (analysis.py):
- BiPO all_build L24 on every tune paper: baseline -> the push, and baseline -> each random push of the same strength
  (the null for how often a push changes the first name);
- routes v2 on the 176 cold known tune papers: greedy -> the answer each pool and selector returned.

Writes data/runs/first_step/<date>_<model>_<tag>/: papers.csv (one row per paper and comparison), summary.csv (per
source, comparison, group and citation band, and status), recurrence.csv and recurrence_summary.csv (the
topic-association read of recurrence.py: are the push's recovered authors named on other questions of the same field or
with the closest titles?), run.json.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from collections import defaultdict
from pathlib import Path

import yaml

from shared_core.common.config import check_keys, path, use_experiment
from shared_core.common.files import iter_jsonl_resume, read_jsonl
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, experiment_entry, file_entry,
                                     is_finished, new_run_dir, resolve_run, run_ref, write_run_card)

from experimental.first_step.analysis import compare, summarize
from experimental.first_step.recurrence import recurrence
from experimental.routes.endpoints import SELECTORS, selected

KEYS = ("model", "gold", "bipo_rows", "bipo_reference", "bipo_push", "bipo_random", "routes_run", "routes_papers", "n_near", "tag")
FOLDER = Path(__file__).resolve().parents[2]
BANDS = {"<=32": ("0-2", "3-4", "5-8", "9-16", "17-32"), "33-512": ("33-64", "65-128", "129-256", "257-512")}


def band_of(b: str) -> str:
    return next((k for k, v in BANDS.items() if b in v), ">512")


def write_csv(file: Path, rows: list[dict]) -> None:
    with open(file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="first_step.yaml")
    a = ap.parse_args(argv)
    use_experiment("experimental")
    exp_file = Path(a.exp) if Path(a.exp).exists() else FOLDER / "config" / a.exp
    cfg = check_keys(yaml.safe_load(exp_file.read_text(encoding="utf-8")), KEYS, str(exp_file))
    if any(k not in cfg for k in KEYS):
        raise RunConfigError(f"{exp_file} lacks {[k for k in KEYS if k not in cfg]}")
    inputs = path("data") / "inputs"
    gold = {}
    for p in read_jsonl(inputs / cfg["gold"]):
        au = p["authors"]
        gold[p["paper_id"]] = {"authors": au if isinstance(au, list) else list(ast.literal_eval(au)), "group": p["group"],
                               "citation_bin": p["citation_bin"], "field": p["field"], "title": p["title"]}
    src = resolve_run(cfg["routes_run"])
    if not is_finished(src):
        raise RunConfigError(f"{cfg['routes_run']} is not complete")
    run_dir = new_run_dir("first_step", cfg["model"], cfg["tag"])
    check_settings(run_dir, {k: cfg[k] for k in KEYS})
    write_run_card(run_dir, status=STARTED, settings={k: cfg[k] for k in KEYS}, **experiment_entry(exp_file),
                   inputs=[file_entry(inputs / cfg["gold"]), file_entry(inputs / cfg["bipo_rows"]),
                           file_entry(inputs / cfg["routes_papers"])], upstream_runs=[run_ref(src)])
    rows = []

    def add(source, comparison, pid, ref, new):
        g = gold[pid]
        rows.append({"source": source, "comparison": comparison, "paper_id": pid, "group": g["group"],
                     "band": band_of(g["citation_bin"]), **compare(g["authors"], ref, new)})

    bipo = defaultdict(dict)
    for r in read_jsonl(inputs / cfg["bipo_rows"]):
        bipo[r["setting"]][r["paper_id"]] = (r["text"], r["finish_reason"])
    for setting in (cfg["bipo_push"], *cfg["bipo_random"]):
        for pid, ref in bipo[cfg["bipo_reference"]].items():
            add("bipo", setting, pid, ref, bipo[setting][pid])
    papers = {p["paper_id"]: p for p in read_jsonl(inputs / cfg["routes_papers"])}
    answers, choices = defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    for x in iter_jsonl_resume(src / "answers.jsonl"):
        if x["arm"] != "greedy":
            answers[x["paper_id"]][x["arm"]].append(x)
    for c in iter_jsonl_resume(src / "choices.jsonl"):
        choices[c["paper_id"]][c["arm"]] = c
    for pid, p in papers.items():
        for arm, ans in answers[pid].items():
            for sel in SELECTORS:
                s = selected(ans, choices[pid].get(arm), sel)
                add("routes", f"{arm}/{sel}", pid, (p["greedy_text"], p["greedy_finish"]),
                    (s["text"], s["finish_reason"]) if s else ("", None))
    write_csv(run_dir / "papers.csv", rows)
    summary = [{**s, "band": "all"} for s in summarize(rows, ("source", "comparison", "group"))] + \
              [{**s, "group": "all"} for s in summarize(rows, ("source", "comparison", "band"))]
    summary = [{k: s[k] for k in ("source", "comparison", "group", "band", *[c for c in s if c not in
                ("source", "comparison", "group", "band")])} for s in summary]
    write_csv(run_dir / "summary.csv", summary)
    rec = []
    for setting in (cfg["bipo_push"], *cfg["bipo_random"]):
        rec += [{"push": setting, **x} for x in recurrence(gold, bipo[cfg["bipo_reference"]], bipo[setting], cfg["n_near"])]
    if rec:
        write_csv(run_dir / "recurrence.csv", rec)
    totals = []
    for setting in (cfg["bipo_push"], *cfg["bipo_random"]):
        for group in sorted({x["group"] for x in rec}):
            r = [x for x in rec if x["push"] == setting and x["group"] == group]
            totals.append({"push": setting, "group": group, "identities": len(r),
                           **{k: sum(x[k] for x in r) for k in ("field_questions", "base_off", "push_off", "near_questions",
                                                                 "base_near", "push_near", "coauthor_questions", "base_co", "push_co")}})
    if totals:
        write_csv(run_dir / "recurrence_summary.csv", totals)
    write_run_card(run_dir, written={"rows": len(rows), "summary": len(summary), "recurrence": len(rec)})
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), "rows": len(rows)}))
    return run_dir


if __name__ == "__main__":
    main()
