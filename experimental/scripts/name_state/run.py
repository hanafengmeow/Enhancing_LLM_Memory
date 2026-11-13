"""Read the hidden state at every name of the model's own answers (study name_state, its README.md), on a GPU:

    python experimental/scripts/name_state/run.py [--exp name_state.yaml] [--limit N] [--tag T]

One forward pass per answer after its open question, nothing generated. Writes
data/runs/name_state/<date>_<model>_<tag>/: rows.jsonl.gz (one row per answer: token log probabilities and its
segments, each with `state_row`, its row in the state files), states_<k>.pt (`{"layers", "first_row", "states"}`,
`states` = [names, layers, d] in the model's dtype), run.json. No label is computed here (read.py does that).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from shared_core.common.config import check_keys, model_spec, path, use_experiment
from shared_core.common.files import compress_jsonl, read_jsonl, save_tensor_atomic, write_jsonl
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, new_run_dir, write_run_card)

from experimental.name_state import collect

EXPERIMENT, STUDY = "experimental", "name_state"
RUN_KEYS = ("model", "answers", "papers", "layers", "batch_size", "part_names")
READ_KEYS = ("folds", "probe_l2", "probe_iters", "shuffles", "auc_bootstrap", "seed")
FOLDER = Path(__file__).resolve().parents[2]


def read_config(exp: str) -> tuple[Path, dict]:
    exp_file = Path(exp) if Path(exp).exists() else FOLDER / "config" / exp
    cfg = check_keys(yaml.safe_load(exp_file.read_text(encoding="utf-8")), (*RUN_KEYS, *READ_KEYS, "tag"), str(exp_file))
    missing = [k for k in (*RUN_KEYS, *READ_KEYS, "tag") if k not in cfg]
    if missing:
        raise RunConfigError(f"{exp_file} lacks {missing}")
    return exp_file, cfg


def main(argv=None, model=None, tokenizer=None) -> Path:
    """``argv``: the command line (None: sys.argv); ``model``, ``tokenizer``: the tests'."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="name_state.yaml", help="experiment file: a path, or a name in experimental/config/")
    ap.add_argument("--limit", type=int, default=None, help="only the first N answers (tag <tag>-smokeN)")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    ap.add_argument("--accept-code-change", default=None, metavar="REASON",
                    help="continue a run begun at another code commit; the reason goes into run.json")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    exp_file, cfg = read_config(a.exp)
    model_spec(cfg["model"])
    inputs_dir = path("data") / "inputs"
    answers = read_jsonl(inputs_dir / cfg["answers"])
    questions = {p["paper_id"]: p["question"] for p in read_jsonl(inputs_dir / cfg["papers"])}
    if a.limit is not None:
        answers = answers[:a.limit]
    if not answers or any(x["paper_id"] not in questions for x in answers):
        raise RunConfigError("no answers, or an answer of a paper without its question")

    tag = (a.tag or cfg["tag"]) + (f"-{default_tag(a.limit)}" if a.limit is not None else "")
    run_dir = new_run_dir(STUDY, cfg["model"], tag)
    settings = {**{k: cfg[k] for k in RUN_KEYS}, "limit": a.limit, "n_answers": len(answers)}
    from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=a.accept_code_change)
    if model is None:
        model, tokenizer = load_model(model_spec(cfg["model"])["hf_id"])
    settings = {**settings, **model_identity(model, tokenizer)}
    check_settings(run_dir, settings, accept_code_change=a.accept_code_change)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp_file),
                   inputs=[file_entry(inputs_dir / cfg[k]) for k in ("answers", "papers")])
    for old in run_dir.glob("states_*.pt"):                 # a run cut before its end starts again: no half set of state files
        old.unlink()

    prepared = collect.prepare(tokenizer, answers, questions)
    rows, pending, pending_rows, first_row, part = [], [], 0, 0, 0

    def flush():
        nonlocal pending, pending_rows, first_row, part
        if pending_rows:
            import torch
            save_tensor_atomic(run_dir / f"states_{part:03d}.pt", {"layers": list(cfg["layers"]), "first_row": first_row,
                                                                   "states": torch.cat(pending)})
            first_row, part, pending, pending_rows = first_row + pending_rows, part + 1, [], 0

    n_names = 0
    for offset in range(0, len(prepared), cfg["batch_size"]):
        batch_rows, states = collect.read_batch(model, tokenizer, prepared[offset:offset + cfg["batch_size"]], list(cfg["layers"]))
        for r in batch_rows:
            for s in r["segments"]:
                s["state_row"] = n_names
                n_names += 1
        rows += batch_rows
        pending.append(states)
        pending_rows += states.shape[0]
        if pending_rows >= cfg["part_names"]:
            flush()
    flush()
    if first_row != n_names or len(rows) != len(answers):
        raise RunConfigError(f"{first_row} states written for {n_names} names, {len(rows)} rows for {len(answers)} answers")
    compress_jsonl(write_jsonl(run_dir / "rows.jsonl", rows))
    write_run_card(run_dir, written={"answers": len(rows), "names": n_names, "state_files": part})
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), "answers": len(rows), "names": n_names, "state_files": part}))
    return run_dir


if __name__ == "__main__":
    main()
