"""Read a candidate_state run (study candidate_state, its README.md): label every stored name, fit the probe, pick one
candidate per paper by each rule, count the true authors each pick names.

    python experimental/scripts/candidate_state/read.py --run candidate_state/<run id>

Writes a run of its own, data/runs/candidate_state/<run id>-read/: picks.csv (one row per paper: the candidate each rule
picked and its M and strict M, the model's own choice), summary.csv (true authors per 100 papers by every rule, per part,
paper group and citation band, and the probe's pick minus the others with 95% intervals over author blocks), names.csv
(one row per stored segment: its label and its out-of-fold probe score, real and shuffled), auc.csv (the probe's AUC of
true vs made-up names per band, pooled and within paper, real and shuffled), run.json. The probe fits run on a GPU when
there is one; no model is loaded.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from shared_core.common.config import path, use_experiment
from shared_core.common.files import iter_jsonl_resume, read_jsonl, stored_path
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, file_entry, is_finished, new_run_dir,
                                     read_run_card, resolve_run, run_ref, write_run_card)

from experimental.candidate_state import picking
from experimental.name_state import probe
from experimental.name_state.reading import within_paper_auc

EXPERIMENT, STUDY = "experimental", "candidate_state"
READ_KEYS = ("model_choice", "folds", "probe_l2", "probe_iters", "shuffles", "n_boot", "seed")
FOLDER = Path(__file__).resolve().parents[2]


def load_layer(run_dir: Path, layer: int, n_names: int) -> torch.Tensor:
    """``[names, d]``: the states of one stored layer from every state file, in row order (one file in memory at a
    time); refused when rows are missing, a file lacks the layer, or the files disagree on their layers."""
    parts, chunks, first_layers = sorted(run_dir.glob("states_*.pt")), [], None
    for p in parts:
        x = torch.load(p, map_location="cpu")
        first_layers = first_layers if first_layers is not None else list(x["layers"])
        if list(x["layers"]) != first_layers or layer not in first_layers or x["first_row"] != sum(c.shape[0] for c in chunks):
            raise RunConfigError(f"{p}: not the next rows of layer {layer} (its layers {x['layers']}, first row {x['first_row']})")
        chunks.append(x["states"][:, first_layers.index(layer)].clone())
        del x
    if not chunks or sum(c.shape[0] for c in chunks) != n_names:
        raise RunConfigError(f"{run_dir}: {sum(c.shape[0] for c in chunks)} states for {n_names} names")
    return torch.cat(chunks)


def write_csv(file: Path, rows: list[dict]) -> None:
    with open(file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the complete GPU run: candidate_state/<run id>")
    ap.add_argument("--exp", default="candidate_state.yaml", help="the experiment file with the read's settings")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    exp_file = Path(a.exp) if Path(a.exp).exists() else FOLDER / "config" / a.exp
    exp = yaml.safe_load(exp_file.read_text(encoding="utf-8"))
    src = resolve_run(a.run)
    if not is_finished(src):
        raise RunConfigError(f"{a.run} is not complete")
    cfg = read_run_card(src)["settings"]
    settings = {"run": run_ref(src), **{k: exp[k] for k in READ_KEYS}}
    out = new_run_dir(STUDY, cfg["model"], src.name.split("_", 2)[2] + "-read", date=src.name.split("_", 1)[0])
    check_settings(out, settings)
    inputs_dir = path("data") / "inputs"
    write_run_card(out, status=STARTED, settings=settings, upstream_runs=[run_ref(src)],
                   inputs=[file_entry(stored_path(inputs_dir / f)) for f in (cfg["candidates"], cfg["papers"], exp["model_choice"])])

    rows = list(iter_jsonl_resume(src / "rows.jsonl"))
    wanted = {r["answer_id"] for r in rows}
    candidates = [c for c in iter_jsonl_resume(inputs_dir / cfg["candidates"]) if c["answer_id"] in wanted]
    if len(candidates) != len(rows):
        raise RunConfigError(f"{len(rows)} stored rows, {len(candidates)} of them found among the input candidates")
    by_id = {c["answer_id"]: c for c in candidates}
    papers = {p["paper_id"]: p for p in read_jsonl(inputs_dir / cfg["papers"])}
    choice = {r["paper_id"]: r for r in csv.DictReader(open(inputs_dir / exp["model_choice"], encoding="utf-8"))}
    segments = picking.segment_table(rows, by_id, papers)
    layers = list(cfg["layers"])

    trainable = picking.usable(segments)
    if not trainable.any():
        raise RunConfigError(f"{a.run}: no name that is a true author or a made-up name")
    y = np.array([s["kind"] == picking.TRUE for s in segments])
    paper_of = np.array([s["paper_id"] for s in segments])
    folds = probe.group_folds([s["block_id"] for s in segments], settings["folds"], settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    shuffled = [y.copy() for _ in range(settings["shuffles"])]
    for s in shuffled:                                       # shuffled among each paper's trainable names only
        s[trainable] = probe.shuffled_within(y[trainable], paper_of[trainable], rng)
    if settings["shuffles"] < 1:
        raise RunConfigError("the read needs at least 1 label shuffle: the probe's null pick")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    band_of = {pid: r["band"] for pid, r in choice.items()}
    band = np.array([band_of[p] for p in paper_of])
    probe_scores, name_scores, aucs = {}, {}, []
    for layer in layers:                                     # one probe per layer, the states of one layer in memory
        X = load_layer(src, layer, len(segments)).to(device)
        scores = picking.out_of_fold_all(X, [y, *shuffled], trainable, folds, settings["probe_l2"], settings["probe_iters"])
        del X
        mean_pick, max_pick, null_pick = picking.probe_picks(layer)
        probe_scores[mean_pick], probe_scores[max_pick] = picking.candidate_scores(segments, scores[0])
        probe_scores[null_pick] = picking.candidate_scores(segments, scores[1])[0]
        name_scores[f"probe_L{layer}"] = scores[0]
        name_scores.update({f"shuffled{j + 1}_L{layer}": o for j, o in enumerate(scores[1:])})
        for b in picking.BANDS:
            m = trainable & ((band == b) if b != "all" else True)
            for label, sc, yy in [("real", scores[0], y)] + [(f"shuffled{j + 1}", o, s) for j, (o, s) in enumerate(zip(scores[1:], shuffled))]:
                within, n_papers = within_paper_auc(sc[m], yy[m], paper_of[m])
                aucs.append({"layer": layer, "band": b, "probe": label, "n_true": int((yy & m).sum()), "n_made_up": int((~yy & m).sum()),
                             "auc": probe.auc(sc[m], yy[m]), "auc_within_paper": within, "papers_with_both": n_papers})
        print(f"[candidate_state] read: layer {layer} done", flush=True)
    picks = picking.pick_table(candidates, papers, choice, probe_scores, settings["seed"])

    write_csv(out / "picks.csv", picks)
    write_csv(out / "summary.csv", picking.summary_table(picks, layers, settings["n_boot"], settings["seed"]))
    write_csv(out / "names.csv", [{**{k: v for k, v in s.items() if k != "state_row"}, **{k: float(v[i]) for k, v in name_scores.items()}}
                                  for i, s in enumerate(segments)])
    write_csv(out / "auc.csv", aucs)
    write_run_card(out, written={"papers": len(picks), "segments": len(segments), "trainable": int(trainable.sum())},
                   layers=layers, device=device)
    write_run_card(out, status=COMPLETE)
    print(json.dumps({"run": str(out), "papers": len(picks), "segments": len(segments), "trainable": int(trainable.sum())}))
    return out


if __name__ == "__main__":
    main()
