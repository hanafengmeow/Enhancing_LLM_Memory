"""Entity voting on a routes run's stored pools, on the CPU (experimental/src/experimental/routes/entity_vote.py):

    python experimental/scripts/routes/entity_vote.py [--exp routes_entity.yaml]

Writes data/runs/routes/<the routes run's id><tag_suffix>/:
  questions.csv  one row per question, pool and method: the emitted answer's M, strict M, H, names, and identities
                 recovered and lost against greedy. Methods: entity:<unit>:<rule> (the names a voting rule keeps) and
                 whole:<selector> (the one branch a whole-answer selector returns from the same pool, as in read.py)
  names.csv      one row per question, pool and pooled name: its votes per branch and per text, the best forward mean
                 of a branch naming it, and whether the evaluator matches it
  summary.csv    per band, pool and method: means; paired differences against greedy and against the pool's whole-answer
                 forward_sum and choice (where asked) with author-block intervals; the share of empty outputs
  name_auc.csv   per band and pool, on questions whose pool holds both matched and unmatched names: the within-question
                 AUC of the branch votes, the text votes and the best forward mean, and votes minus forward mean, paired
  run.json
No threshold beyond the declared rules; exploratory, tune only.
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

from experimental.routes.endpoints import matched, selected
from experimental.routes.entity_vote import emit, pool_names, representative

KEYS = ("model", "run", "arms", "units", "rules", "whole_selectors", "tag_suffix")
FOLDER = Path(__file__).resolve().parents[2]
BANDS = {"<=32": ("0-2", "3-4", "5-8", "9-16", "17-32"), "33-512": ("33-64", "65-128", "129-256", "257-512")}
METRICS = ("m", "m_strict", "h", "names", "recovered", "lost_ids")
REFS = ("greedy", "whole:forward_sum", "whole:forward_mean", "whole:choice")   # paired comparators in summary.csv


def band_of(b: str) -> str:
    return next((k for k, v in BANDS.items() if b in v), ">512")


def write_csv(file: Path, rows: list[dict]) -> None:
    with open(file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def scored(gold: list[str], greedy_true: set, text: str, finish: str | None) -> dict:
    m = matched(gold, text, finish)
    return {"m": len(m["true"]), "m_strict": len(m["strict"]), "h": m["h"], "names": m["names"],
            "recovered": len(m["true"] - greedy_true), "lost_ids": len(greedy_true - m["true"])}


def auc(pos: list[float], neg: list[float]) -> float:
    p, n = np.array(pos, dtype=float)[:, None], np.array(neg, dtype=float)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (p.size * n.size))


def question_rows(paper: dict, arm: str, cands: list[dict], answers: list[dict], choice: dict | None, asked: bool,
                  cfg: dict) -> tuple[list[dict], list[dict]]:
    gold = paper["gold"]["authors"]
    g = matched(gold, paper["greedy_text"], paper["greedy_finish"])["true"]
    base = {"paper_id": paper["paper_id"], "band": band_of(paper["citation_bin"]), "block_id": paper["block_id"], "arm": arm}
    names, units = pool_names(cands)
    rows = []
    for unit in cfg["units"]:
        for rule in cfg["rules"]:
            out = emit(names, units, rule, unit)
            rows.append({**base, "method": f"entity:{unit}:{rule}", "empty": int(not out),
                         **scored(gold, g, "; ".join(out), "stop")})
    rows.append({**base, "method": "greedy", "empty": 0, **scored(gold, g, paper["greedy_text"], paper["greedy_finish"])})
    for sel in cfg["whole_selectors"]:
        if sel == "choice" and not asked:
            continue
        a = selected(answers, choice, sel)
        rows.append({**base, "method": f"whole:{sel}", "empty": int(a is None),
                     **scored(gold, g, a["text"] if a else "", a["finish_reason"] if a else "stop")})
    by_index = {c["candidate"]: c for c in cands}
    fwd = {}
    for a in answers:
        for i in a["members"]:
            if by_index[i]["text"] == a["text"]:
                fwd[i] = a["forward_mean"]
    name_rows = []
    for k, e in names.items():
        form = representative(e)
        best = [fwd[i] for i in e["cands"] if i in fwd]
        name_rows.append({**base, "key": k, "form": form, "n_forms": len(e["forms"]),
                          "forms": json.dumps(dict(e["forms"]), ensure_ascii=False), "branches": e["branches"],
                          "texts": e["texts"], "best_forward_mean": max(best) if best else None,
                          "true": int(bool(matched(gold, form, "stop")["true"]))})
    return rows, name_rows


def summarize(qrows: list[dict], n_boot: int, seed: int, level: float) -> list[dict]:
    out = []
    by = defaultdict(dict)
    for r in qrows:
        by[(r["paper_id"], r["arm"])][r["method"]] = r
    for band in ("all", *BANDS, ">512"):
        for arm in sorted({r["arm"] for r in qrows}):
            methods = sorted({r["method"] for r in qrows if r["arm"] == arm})
            for meth in methods:
                rs = [r for r in qrows if r["arm"] == arm and r["method"] == meth and band in ("all", r["band"])]
                if not rs:
                    continue
                row = {"band": band, "arm": arm, "method": meth, "questions": len(rs), "empty": float(np.mean([r["empty"] for r in rs]))}
                blocks = [r["block_id"] for r in rs]
                for k in METRICS:
                    row[f"{k}_total"] = int(sum(r[k] for r in rs))
                for k in ("m", "m_strict", "h", "names"):
                    row[f"{k}_mean"] = float(np.mean([r[k] for r in rs]))
                for ref in REFS:
                    if meth == ref or not all(ref in by[(r["paper_id"], arm)] for r in rs):
                        continue
                    for k in ("m", "m_strict", "h", "names"):
                        d = np.array([r[k] - by[(r["paper_id"], arm)][ref][k] for r in rs], dtype=float)
                        tag = f"d_{k}_vs_{ref.split(':')[-1]}"
                        row[tag] = float(d.mean())
                        row[f"{tag}_low"], row[f"{tag}_high"] = bootstrap_ci(d, n_boot, seed, level, blocks)
                out.append(row)
    return out


def name_auc(nrows: list[dict], n_boot: int, seed: int, level: float) -> list[dict]:
    """Per band and pool. Vote AUC over every pooled name (descriptive), on questions whose pool holds matched and
    unmatched names. The paired comparison, votes against the best forward mean, uses only the names that carry a
    forward score, on both sides (Codex review, 2026-11-17: the same names in both AUCs), with its question count and
    the share of names scored. The label is the evaluator's match of the returned form."""
    per_q = defaultdict(list)
    for r in nrows:
        per_q[(r["paper_id"], r["arm"])].append(r)
    qs = []
    for (pid, arm), rs in per_q.items():
        q = {"paper_id": pid, "arm": arm, "band": rs[0]["band"], "block_id": rs[0]["block_id"], "names": len(rs),
             "scored": sum(r["best_forward_mean"] is not None for r in rs)}
        pos, neg = [r for r in rs if r["true"]], [r for r in rs if not r["true"]]
        if pos and neg:
            for s in ("branches", "texts"):
                q[f"all_{s}"] = auc([r[s] for r in pos], [r[s] for r in neg])
        sp = [r for r in pos if r["best_forward_mean"] is not None]
        sn = [r for r in neg if r["best_forward_mean"] is not None]
        if sp and sn:
            q["common_branches"] = auc([r["branches"] for r in sp], [r["branches"] for r in sn])
            q["common_forward"] = auc([r["best_forward_mean"] for r in sp], [r["best_forward_mean"] for r in sn])
        qs.append(q)
    out = []
    for band in ("all", *BANDS, ">512"):
        for arm in sorted({q["arm"] for q in qs}):
            rs = [q for q in qs if q["arm"] == arm and band in ("all", q["band"])]
            if not rs:
                continue
            row = {"band": band, "arm": arm, "names_scored_share": sum(q["scored"] for q in rs) / max(1, sum(q["names"] for q in rs))}
            for col, f in (("auc_votes_branches", lambda q: q.get("all_branches")), ("auc_votes_texts", lambda q: q.get("all_texts")),
                           ("common_auc_votes", lambda q: q.get("common_branches")), ("common_auc_forward", lambda q: q.get("common_forward")),
                           ("common_votes_minus_forward", lambda q: q["common_branches"] - q["common_forward"]
                            if "common_forward" in q else None)):
                v = [q for q in rs if f(q) is not None]
                row[f"{col}_questions"] = len(v)
                if v:
                    d = np.array([f(q) for q in v], dtype=float)
                    row[col] = float(d.mean())
                    row[f"{col}_low"], row[f"{col}_high"] = bootstrap_ci(d, n_boot, seed, level, [q["block_id"] for q in v])
            out.append(row)
    return out


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="routes_entity.yaml")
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
    cands, answers, choices = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    for c in iter_jsonl_resume(src / "candidates.jsonl"):
        if c["arm"] in cfg["arms"]:
            cands[c["paper_id"]][c["arm"]].append(c)
    for x in iter_jsonl_resume(src / "answers.jsonl"):
        if x["arm"] in cfg["arms"]:
            answers[x["paper_id"]][x["arm"]].append(x)
    for c in iter_jsonl_resume(src / "choices.jsonl"):
        if c["arm"] in cfg["arms"]:
            choices[c["paper_id"]][c["arm"]] = c
    if len(cands) != src_cfg["n_papers"] or any(set(cands[p]) != set(cfg["arms"]) for p in cands):
        raise RunConfigError(f"{cfg['run']}: the arms {cfg['arms']} do not cover every paper of its cohort")
    settings = {**{k: cfg[k] for k in KEYS}, "n_bootstrap": ev["n_bootstrap"], "ci_level": ev["ci_level"], "seed": src_cfg["seed"]}
    out = new_run_dir("routes", cfg["model"], src.name.split("_", 2)[2] + cfg["tag_suffix"], date=src.name.split("_", 1)[0])
    check_settings(out, settings)
    write_run_card(out, status=STARTED, settings=settings, **experiment_entry(exp_file), upstream_runs=[run_ref(src)])
    choice_ks = src_cfg.get("choice_ks", [])
    qrows, nrows = [], []
    for pid in sorted(cands):
        for arm in cfg["arms"]:
            q, n = question_rows(papers[pid], arm, cands[pid][arm], answers[pid][arm], choices[pid].get(arm),
                                 len(cands[pid][arm]) in choice_ks, cfg)
            qrows += q
            nrows += n
    write_csv(out / "questions.csv", qrows)
    write_csv(out / "names.csv", nrows)
    summary = summarize(qrows, ev["n_bootstrap"], src_cfg["seed"], ev["ci_level"])
    write_csv(out / "summary.csv", summary)
    na = name_auc(nrows, ev["n_bootstrap"], src_cfg["seed"], ev["ci_level"])
    write_csv(out / "name_auc.csv", na)
    write_run_card(out, written={"questions": len(qrows), "names": len(nrows), "summary": len(summary), "name_auc": len(na)})
    write_run_card(out, status=COMPLETE)
    print(json.dumps({"run": str(out), "papers": len(cands)}))
    return out


if __name__ == "__main__":
    main()
