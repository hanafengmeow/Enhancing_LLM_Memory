"""Read the hidden state after every name of every forced-start candidate (study candidate_state, its README.md), on a GPU:

    python experimental/scripts/candidate_state/run.py [--exp candidate_state.yaml] [--limit N] [--tag T]

One forward pass per candidate after its open question (teacher forcing, nothing generated), with name_state's reader
(experimental.name_state.collect). Writes data/runs/candidate_state/<date>_<model>_<tag>/: rows.jsonl.gz (one row per
candidate: its token log probabilities and its segments between semicolons, each with `state_row`, its row in the
state files), states_<k>.pt (`{"layers", "first_row", "states"}`, `states` = [names, layers, d] in the model's dtype),
run.json. No label is computed here (read.py does that). `--limit N`: the first N papers' candidates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from shared_core.common.config import check_keys, model_spec, path, use_experiment
from shared_core.common.files import compress_jsonl, iter_jsonl_resume, read_jsonl, save_tensor_atomic, stored_path, write_jsonl
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, new_run_dir, write_run_card)

from experimental.name_state import collect

EXPERIMENT, STUDY = "experimental", "candidate_state"
RUN_KEYS = ("model", "candidates", "papers", "layers", "batch_size", "part_names")
READ_KEYS = ("model_choice", "folds", "probe_l2", "probe_iters", "shuffles", "n_boot", "seed")
FOLDER = Path(__file__).resolve().parents[2]


def read_config(exp: str) -> tuple[Path, dict]:
    exp_file = Path(exp) if Path(exp).exists() else FOLDER / "config" / exp
    keys = (*RUN_KEYS, *READ_KEYS, "tag")
    cfg = check_keys(yaml.safe_load(exp_file.read_text(encoding="utf-8")), keys, str(exp_file))
    missing = [k for k in keys if k not in cfg]
    if missing:
        raise RunConfigError(f"{exp_file} lacks {missing}")
    return exp_file, cfg


def load_candidates(inputs_dir: Path, cfg: dict, limit: int | None) -> list[dict]:
    """The candidates in file order (paper by paper, candidate 0 first); with ``limit`` those of the first N papers."""
    rows, papers = [], []
    for r in iter_jsonl_resume(inputs_dir / cfg["candidates"]):
        if not papers or papers[-1] != r["paper_id"]:
            if limit is not None and len(papers) == limit:
                break
            papers.append(r["paper_id"])
        rows.append(r)
    return rows


def main(argv=None, model=None, tokenizer=None) -> Path:
    """``argv``: the command line (None: sys.argv); ``model``, ``tokenizer``: the tests'."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="candidate_state.yaml", help="experiment file: a path, or a name in experimental/config/")
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers' candidates (tag <tag>-smokeN)")
    ap.add_argument("--tag", default=None, help="run tag (default: the experiment file's)")
    ap.add_argument("--accept-code-change", default=None, metavar="REASON",
                    help="continue a run begun at another code commit; the reason goes into run.json")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    exp_file, cfg = read_config(a.exp)
    model_spec(cfg["model"])
    inputs_dir = path("data") / "inputs"
    candidates = load_candidates(inputs_dir, cfg, a.limit)
    questions = {p["paper_id"]: p["question"] for p in read_jsonl(inputs_dir / cfg["papers"])}
    if not candidates or any(x["paper_id"] not in questions for x in candidates):
        raise RunConfigError("no candidates, or a candidate of a paper without its question")

    tag = (a.tag or cfg["tag"]) + (f"-{default_tag(a.limit)}" if a.limit is not None else "")
    run_dir = new_run_dir(STUDY, cfg["model"], tag)
    settings = {**{k: cfg[k] for k in RUN_KEYS}, "limit": a.limit, "n_candidates": len(candidates)}
    from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=a.accept_code_change)
    if model is None:
        model, tokenizer = load_model(model_spec(cfg["model"])["hf_id"])
    settings = {**settings, **model_identity(model, tokenizer)}
    check_settings(run_dir, settings, accept_code_change=a.accept_code_change)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp_file),
                   inputs=[file_entry(stored_path(inputs_dir / cfg[k])) for k in ("candidates", "papers")])
    for old in run_dir.glob("states_*.pt"):                 # a run cut before its end starts again: no half set of state files
        old.unlink()

    prepared = collect.prepare(tokenizer, candidates, questions)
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
        if offset // cfg["batch_size"] % 200 == 0:
            print(f"[candidate_state] {offset + len(batch_rows)} of {len(prepared)} candidates, {n_names} names", flush=True)
    flush()
    if first_row != n_names or len(rows) != len(candidates):
        raise RunConfigError(f"{first_row} states written for {n_names} names, {len(rows)} rows for {len(candidates)} candidates")
    compress_jsonl(write_jsonl(run_dir / "rows.jsonl", rows))
    write_run_card(run_dir, written={"candidates": len(rows), "names": n_names, "state_files": part})
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), "candidates": len(rows), "names": n_names, "state_files": part}))
    return run_dir


if __name__ == "__main__":
    main()
