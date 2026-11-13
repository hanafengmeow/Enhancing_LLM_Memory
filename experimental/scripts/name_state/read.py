"""Read a name_state run (study name_state, its README.md): label every stored name, fit the probes, write the AUCs.

    python experimental/scripts/name_state/read.py --run name_state/<run id>

Writes a run of its own, data/runs/name_state/<run id>-read/: names.csv (one row per stored name: what it is, the
simple scores, the probe's out-of-fold score per layer), auc.csv (every score in every group of names),
kinds.csv (how many names of each kind per citation band, paper group and source), run.json. The probes run on a GPU when
there is one (60 fits on about 80,000 names of 5,120 features: minutes there, hours on 4 CPU cores); no model is loaded.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from shared_core.common.config import path, use_experiment
from shared_core.common.files import iter_jsonl_resume, read_jsonl
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, file_entry, is_finished, new_run_dir,
                                     read_run_card, resolve_run, run_ref, write_run_card)

from experimental.name_state import probe, reading

EXPERIMENT, STUDY = "experimental", "name_state"
READ_KEYS = ("folds", "probe_l2", "probe_iters", "shuffles", "auc_bootstrap", "seed")
FOLDER = Path(__file__).resolve().parents[2]


def load_states(run_dir: Path, n_names: int) -> tuple[list[int], torch.Tensor]:
    """``(layers, states [names, layers, d])`` of a run's state files, in row order; refused when rows are missing."""
    parts = sorted(run_dir.glob("states_*.pt"))
    loaded = [torch.load(p, map_location="cpu") for p in parts]
    if not loaded or [x["first_row"] for x in loaded] != list(np.cumsum([0] + [x["states"].shape[0] for x in loaded[:-1]])):
        raise RunConfigError(f"{run_dir}: its state files are not one unbroken sequence of rows")
    states = torch.cat([x["states"] for x in loaded])
    if states.shape[0] != n_names or any(x["layers"] != loaded[0]["layers"] for x in loaded):
        raise RunConfigError(f"{run_dir}: {states.shape[0]} states for {n_names} names, or state files of different layers")
    return list(loaded[0]["layers"]), states


def write_csv(file: Path, rows: list[dict]) -> None:
    with open(file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the complete GPU run: name_state/<run id>")
    ap.add_argument("--exp", default="name_state.yaml", help="the experiment file with the read's settings")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    import yaml
    exp_file = Path(a.exp) if Path(a.exp).exists() else FOLDER / "config" / a.exp
    exp = yaml.safe_load(exp_file.read_text(encoding="utf-8"))
    src = resolve_run(a.run)
    if not is_finished(src):
        raise RunConfigError(f"{a.run} is not complete")
    card = read_run_card(src)
    cfg = card["settings"]
    settings = {"run": run_ref(src), **{k: exp[k] for k in READ_KEYS}}
    out = new_run_dir(STUDY, cfg["model"], src.name.split("_", 2)[2] + "-read", date=src.name.split("_", 1)[0])
    check_settings(out, settings)
    inputs_dir = path("data") / "inputs"
    write_run_card(out, status=STARTED, settings=settings, upstream_runs=[run_ref(src)],
                   inputs=[file_entry(inputs_dir / cfg[k]) for k in ("answers", "papers")])

    rows = list(iter_jsonl_resume(src / "rows.jsonl"))
    answers = {x["answer_id"]: x for x in read_jsonl(inputs_dir / cfg["answers"])}
    papers = {p["paper_id"]: p for p in read_jsonl(inputs_dir / cfg["papers"])}
    table = reading.name_table(rows, answers, papers)
    layers, states = load_states(src, len(table))
    names = reading.usable(table)
    if not names:
        raise RunConfigError(f"{a.run}: no name that is a true author or a made-up name")
    keep = torch.as_tensor([n["state_row"] for n in names])
    y = np.array([n["kind"] == reading.TRUE for n in names])
    papers_of = np.array([n["paper_id"] for n in names])
    folds = probe.group_folds([n["block_id"] for n in names], settings["folds"], settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    shuffled = [probe.shuffled_within(y, papers_of, rng) for _ in range(settings["shuffles"])]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scores, nulls = {k: np.array([n[k] for n in names], dtype=float) for k in reading.SIMPLE}, []
    for j, layer in enumerate(layers):
        X = states[keep, j].to(device=device, dtype=torch.float32)
        outs = probe.out_of_fold_scores(X, [y, *shuffled], folds, settings["probe_l2"], settings["probe_iters"])
        scores[f"probe_L{layer}"] = outs[0]
        nulls.append({"layer": layer, "auc": probe.auc(outs[0], y),
                      "auc_shuffled": [probe.auc(o, s) for o, s in zip(outs[1:], shuffled)]})
        del X
    for n, i in zip(names, range(len(names))):
        n.update({k: float(v[i]) for k, v in scores.items() if k.startswith("probe_L")})
    write_csv(out / "names.csv", [{k: v for k, v in n.items() if k != "state_row"} for n in names])
    kinds = Counter((reading.band_of(t["citation_bin"]), t["group"], t["source"], t["kind"]) for t in table)
    write_csv(out / "kinds.csv", [{"band": b, "group": g, "source": s, "kind": k, "names": n} for (b, g, s, k), n in sorted(kinds.items())])
    write_csv(out / "auc.csv", reading.auc_table(names, scores, settings["auc_bootstrap"], settings["seed"],
                                                 interval_for=tuple(k for k in scores if k.startswith("probe_L"))))
    write_run_card(out, written={"names": len(names), "stored": len(table)}, layers=layers, probe_null=nulls, device=device)
    write_run_card(out, status=COMPLETE)
    print(json.dumps({"run": str(out), "names": len(names), "stored": len(table), "probe_null": nulls}))
    return out


if __name__ == "__main__":
    main()
