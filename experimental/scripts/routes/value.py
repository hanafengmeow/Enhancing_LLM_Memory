"""The value read of a routes run's forced starts on the CPU (experimental/src/experimental/routes/value.py):

    python experimental/scripts/routes/value.py [--exp routes_value.yaml]

Writes data/runs/routes/<the routes run's id>-value/: branches.csv (one row per forced start: utilities, scores,
vocabulary rank), questions.csv (per question, utility and score: the endpoints; a forward score's row also holds
start_logp's endpoints on the same scored branches, so the two are paired), summary.csv (per citation band, utility and
score: questions, mixed questions, the share of branches scored; on mixed questions the mean top - base and auc, and
for a forward score its paired difference from start_logp on the same branches; on all questions and on mixed ones
the mean covariance and tilt per policy and beta; every mean with an author-block interval), run.json.
No threshold; exploratory.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from shared_core.common.config import check_keys, load_config, path, use_experiment
from shared_core.common.files import iter_jsonl_resume, read_jsonl
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, experiment_entry, is_finished,
                                     new_run_dir, read_run_card, resolve_run, run_ref, write_run_card)
from shared_core.stats.paired import bootstrap_ci

from experimental.routes.value import POLICIES, SCORES, UTILITIES, branches, question_stats

KEYS = ("model", "run", "arm", "betas", "tag_suffix")
FOLDER = Path(__file__).resolve().parents[2]
BANDS = {"<=32": ("0-2", "3-4", "5-8", "9-16", "17-32"), "33-512": ("33-64", "65-128", "129-256", "257-512")}


def band_of(b: str) -> str:
    return next((k for k, v in BANDS.items() if b in v), ">512")


def write_csv(file: Path, rows: list[dict]) -> None:
    with open(file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


# (the utility's name in the tables, the utility column, keep the branches that repeat the greedy text?)
READS = [(u, u, True) for u in UTILITIES] + [("new_true_non_greedy", "new_true", False)]


def per_question(rows_by_q: dict, papers: dict, betas: list[float]) -> list[dict]:
    """new_true_non_greedy: new_true on the branches whose continuation is not the greedy text (a sensitivity read:
    such a branch cannot name a new author by definition, and it is usually the top start)."""
    out = []
    for pid, all_rows in rows_by_q.items():
        p = papers[pid]
        for name, util, keep_greedy in READS:
            rows = all_rows if keep_greedy else [r for r in all_rows if not r["is_greedy_text"]]
            if not rows:
                continue
            for score in SCORES:
                q = question_stats(rows, score, util, betas)
                row = {"paper_id": pid, "band": band_of(p["citation_bin"]), "block_id": p["block_id"], "utility": name,
                       "score": score, **q}
                if score != "start_logp":
                    ref = question_stats([r for r in rows if r[score] is not None], "start_logp", util, betas)
                    row.update({f"ref_{k}": v for k, v in ref.items() if k in ("top", "auc", "base")})
                out.append(row)
    return out


def summarize(qrows: list[dict], betas: list[float], n_boot: int, seed: int, level: float) -> list[dict]:
    out = []

    def mean_ci(rs, f):
        d = np.array([f(r) for r in rs], dtype=float)
        lo, hi = bootstrap_ci(d, n_boot, seed, level, [r["block_id"] for r in rs])
        return float(d.mean()), lo, hi

    for band in ("all", *BANDS, ">512"):
        for util in [name for name, _, _ in READS]:
            for score in SCORES:
                rs = [r for r in qrows if r["utility"] == util and r["score"] == score and band in ("all", r["band"])]
                if not rs:
                    continue
                mixed = [r for r in rs if r["mixed"]]
                row = {"band": band, "utility": util, "score": score, "questions": len(rs), "mixed": len(mixed),
                       "scored_share": sum(r["scored"] for r in rs) / sum(r["branches"] for r in rs)}
                cols = [("top_minus_base", lambda r: r["top"] - r["base"]), ("auc", lambda r: r["auc"])]
                if score != "start_logp":
                    cols += [("top_minus_ref", lambda r: r["top"] - r["ref_top"]), ("auc_minus_ref", lambda r: r["auc"] - r["ref_auc"])]
                for name, f in cols:
                    if mixed:
                        row[name], row[f"{name}_low"], row[f"{name}_high"] = mean_ci(mixed, f)
                stats = [f"cov_{p}" for p in POLICIES] + [f"tilt_{p}_{b:g}" for p in POLICIES for b in betas]
                for k in stats:
                    row[k], row[f"{k}_low"], row[f"{k}_high"] = mean_ci(rs, lambda r: r[k])
                    if mixed:
                        row[f"{k}_mixed"] = float(np.mean([r[k] for r in mixed]))
                out.append(row)
    return out


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="routes_value.yaml")
    a = ap.parse_args(argv)
    use_experiment("experimental")
    exp_file = Path(a.exp) if Path(a.exp).exists() else FOLDER / "config" / a.exp
    cfg = check_keys(yaml.safe_load(exp_file.read_text(encoding="utf-8")), KEYS, str(exp_file))
    if any(k not in cfg for k in KEYS):
        raise RunConfigError(f"{exp_file} lacks {[k for k in KEYS if k not in cfg]}")
    src = resolve_run(cfg["run"])
    if not is_finished(src):
        raise RunConfigError(f"{cfg['run']} is not complete")
    src_cfg = read_run_card(src)["settings"]
    ev = load_config()["evaluate"]
    papers = {p["paper_id"]: p for p in read_jsonl(path("data") / "inputs" / src_cfg["papers"])}
    cands, answers = defaultdict(list), defaultdict(list)
    for c in iter_jsonl_resume(src / "candidates.jsonl"):
        if c["arm"] == cfg["arm"]:
            cands[c["paper_id"]].append(c)
    for x in iter_jsonl_resume(src / "answers.jsonl"):
        if x["arm"] == cfg["arm"]:
            answers[x["paper_id"]].append(x)
    if not cands or set(cands) - set(papers) or len(cands) != src_cfg["n_papers"]:
        raise RunConfigError(f"{cfg['run']}: arm {cfg['arm']} does not cover every paper of its cohort")
    settings = {**{k: cfg[k] for k in KEYS}, "n_bootstrap": ev["n_bootstrap"], "ci_level": ev["ci_level"],
                "seed": src_cfg["seed"]}
    out = new_run_dir("routes", cfg["model"], src.name.split("_", 2)[2] + cfg["tag_suffix"], date=src.name.split("_", 1)[0])
    check_settings(out, settings)
    write_run_card(out, status=STARTED, settings=settings, **experiment_entry(exp_file), upstream_runs=[run_ref(src)])
    rows_by_q = {pid: branches(papers[pid], cands[pid], answers[pid]) for pid in sorted(cands)}
    write_csv(out / "branches.csv", [r for rows in rows_by_q.values() for r in rows])
    qrows = per_question(rows_by_q, papers, cfg["betas"])
    write_csv(out / "questions.csv", qrows)
    summary = summarize(qrows, cfg["betas"], ev["n_bootstrap"], src_cfg["seed"], ev["ci_level"])
    write_csv(out / "summary.csv", summary)
    write_run_card(out, written={"papers": len(rows_by_q), "branches": sum(map(len, rows_by_q.values())),
                                 "questions": len(qrows), "summary": len(summary)})
    write_run_card(out, status=COMPLETE)
    print(json.dumps({"run": str(out), "papers": len(rows_by_q)}))
    return out


if __name__ == "__main__":
    main()
