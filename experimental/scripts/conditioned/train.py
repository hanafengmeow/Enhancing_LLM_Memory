"""Study conditioned, training one push (experimental/src/experimental/conditioned/README.md):

    python experimental/scripts/conditioned/train.py --push constant|map [--exp conditioned.yaml]

Writes data/runs/conditioned/<date>_<model>_<tag>-<push>/: epochs.csv (per epoch the training loss and the held-out
check), eval.jsonl.gz (per epoch and tune pair the log p under +push and -push and the push length), modules/epoch_XX.pt
(the push's weights after each epoch), run.json (with the cap and the median state length it came from).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import yaml

from shared_core.common.config import check_keys, model_spec, path, use_experiment
from shared_core.common.files import compress_jsonl, read_jsonl, save_tensor_atomic, write_jsonl
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, experiment_entry, file_entry,
                                     new_run_dir, write_run_card)
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity

from experimental.conditioned.model_io import question_states
from experimental.conditioned.pushes import KINDS, make_push
from experimental.conditioned.training import select_pairs, train

EXPERIMENT, STUDY = "experimental", "conditioned"
TRAIN_KEYS = ("model", "pairs", "eval_pairs", "group", "state_block", "push_block", "map_hidden", "cap_frac", "beta",
              "learning_rate", "weight_decay", "adam_betas", "adam_epsilon", "warmup_steps", "max_grad_norm", "batch_size",
              "eval_batch_size", "epochs", "seed", "state_batch_size")
GEN_KEYS = ("eval_epoch", "max_new_tokens", "gen_batch_size")
FOLDER = Path(__file__).resolve().parents[2]


def read_config(exp: str) -> tuple[Path, dict]:
    exp_file = Path(exp) if Path(exp).exists() else FOLDER / "config" / exp
    keys = (*TRAIN_KEYS, *GEN_KEYS, "tag")
    cfg = check_keys(yaml.safe_load(exp_file.read_text(encoding="utf-8")), keys, str(exp_file))
    if any(k not in cfg for k in keys):
        raise RunConfigError(f"{exp_file} lacks {[k for k in keys if k not in cfg]}")
    return exp_file, cfg


def main(argv=None, model=None, tokenizer=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--push", required=True, choices=KINDS)
    ap.add_argument("--exp", default="conditioned.yaml")
    ap.add_argument("--limit", type=int, default=None, help="tests only: the first N pairs of each file")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    exp_file, cfg = read_config(a.exp)
    inputs = path("data") / "inputs"
    pairs = select_pairs(read_jsonl(inputs / cfg["pairs"]), cfg["group"])[:a.limit]
    eval_pairs = select_pairs(read_jsonl(inputs / cfg["eval_pairs"]), cfg["group"])[:a.limit]
    if not pairs or not eval_pairs or {p["paper_id"] for p in pairs} & {p["paper_id"] for p in eval_pairs}:
        raise RunConfigError("no pairs, or a paper both in training and in the check")
    run_dir = new_run_dir(STUDY, cfg["model"], f"{cfg['tag']}-{a.push}" + (f"-limit{a.limit}" if a.limit else ""))
    settings = {**{k: cfg[k] for k in TRAIN_KEYS}, "push": a.push, "limit": a.limit,
                "n_pairs": len(pairs), "n_eval_pairs": len(eval_pairs)}
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS)
    if model is None:
        model, tokenizer = load_model(model_spec(cfg["model"])["hf_id"])
    for p in model.parameters():
        p.requires_grad_(False)
    settings = {**settings, **model_identity(model, tokenizer)}
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp_file),
                   inputs=[file_entry(inputs / cfg["pairs"]), file_entry(inputs / cfg["eval_pairs"])])
    every = pairs + eval_pairs
    s, n = question_states(model, tokenizer, [p["x"] for p in every], cfg["state_block"], cfg["push_block"],
                           cfg["state_batch_size"])
    states = {p["paper_id"]: s[i] for i, p in enumerate(every)}
    median = float(n[:len(pairs)].median())
    cap = cfg["cap_frac"] * median
    torch.manual_seed(cfg["seed"])                    # the push's initial weights follow the recorded seed (Codex's review)
    module = make_push(a.push, model.config.hidden_size, cfg["map_hidden"], cap)
    write_run_card(run_dir, push_cap={"median_state_norm": median, "cap": cap}, init_seed=cfg["seed"])
    (run_dir / "modules").mkdir(exist_ok=True)
    save_tensor_atomic(run_dir / "modules" / "epoch_00.pt", {k: v.detach().cpu() for k, v in module.state_dict().items()})
    eval_rows, epochs = [], []

    def on_epoch(epoch, row, rows):
        save_tensor_atomic(run_dir / "modules" / f"epoch_{epoch:02d}.pt",
                           {k: v.detach().cpu() for k, v in module.state_dict().items()})
        eval_rows.extend({"epoch": epoch, **r} for r in rows)
        epochs.append(row)
        with open(run_dir / "epochs.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(epochs[0]))
            w.writeheader()
            w.writerows(epochs)
        print(json.dumps(row), flush=True)

    train(model, tokenizer, module, states, pairs, eval_pairs, cfg, on_epoch)
    compress_jsonl(write_jsonl(run_dir / "eval.jsonl", eval_rows))
    write_run_card(run_dir, written={"epochs": len(epochs), "eval_rows": len(eval_rows)})
    write_run_card(run_dir, status=COMPLETE)
    return run_dir


if __name__ == "__main__":
    main()
