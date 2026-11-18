"""Study conditioned, the answer-free evaluation (experimental/src/experimental/conditioned/evaluation.py):

    python experimental/scripts/conditioned/generate.py --constant-run conditioned/<id> --map-run conditioned/<id>
        [--exp conditioned.yaml]

Loads both pushes at eval_epoch, computes every known tune paper's question state, and generates the open answer
(greedy, 96 tokens) under each setting. Writes data/runs/conditioned/<date>_<model>_<tag>-generate/: rows.jsonl.gz (one
row per paper and setting: text, finish reason, tokens, push length, donor), run.json. The true authors are not read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from shared_core.common.config import model_spec, path, use_experiment
from shared_core.common.files import compress_jsonl, read_jsonl, write_jsonl
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, experiment_entry, file_entry,
                                     is_finished, new_run_dir, read_run_card, resolve_run, run_ref, write_run_card)
from shared_core.llm.generation import generate_batch
from shared_core.llm.hooks import Steer
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity

from experimental.conditioned.evaluation import SETTINGS, setting_pushes
from experimental.conditioned.model_io import question_states
from experimental.conditioned.pushes import make_push

FOLDER = Path(__file__).resolve().parents[2]
SAME = ("model", "eval_pairs", "group", "state_block", "push_block", "map_hidden", "cap_frac", "seed")


PROTOCOL = ("pairs", "beta", "learning_rate", "weight_decay", "adam_betas", "adam_epsilon", "warmup_steps",
            "max_grad_norm", "batch_size", "epochs", "limit", "state_batch_size")     # must agree between the two parents


def load_push(ref: str, kind: str, cfg: dict, d: int, device) -> tuple[torch.nn.Module, Path, dict, dict]:
    """The push of a complete training of ``kind`` at eval_epoch, its run, its card and the checkpoint's file entry."""
    src = resolve_run(ref)
    card = read_run_card(src)
    s = card["settings"]
    if not is_finished(src) or s["push"] != kind or any(s[k] != cfg[k] for k in SAME):
        raise RunConfigError(f"{ref} is not a complete {kind} training with this experiment's settings ({SAME})")
    ckpt = src / "modules" / f"epoch_{cfg['eval_epoch']:02d}.pt"
    m = make_push(kind, d, cfg["map_hidden"], card["push_cap"]["cap"])
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m.to(device).eval(), src, card, file_entry(ckpt)


def same_pilot(cards: list[dict], eval_file: Path) -> None:
    """The two parents were trained under one protocol, on the same input bytes, with the same realized cap, and the
    evaluation file is the one they recorded (Codex's review, 2026-11-17)."""
    a, b = cards
    diff = [k for k in PROTOCOL if a["settings"].get(k) != b["settings"].get(k)]
    if diff:
        raise RunConfigError(f"the constant and map trainings differ in {diff}")
    if sorted((e["file"], e["sha256"]) for e in a["inputs"]) != sorted((e["file"], e["sha256"]) for e in b["inputs"]):
        raise RunConfigError("the constant and map trainings read different input files")
    if a["push_cap"] != b["push_cap"]:
        raise RunConfigError(f"the realized caps differ: {a['push_cap']} vs {b['push_cap']}")
    mine = file_entry(eval_file)
    if not any(e["file"] == mine["file"] and e["sha256"] == mine["sha256"] for e in a["inputs"]):
        raise RunConfigError(f"{mine['file']} is not the evaluation input the trainings recorded")


def main(argv=None, model=None, tokenizer=None) -> Path:
    import importlib.util
    spec = importlib.util.spec_from_file_location("conditioned_train", Path(__file__).with_name("train.py"))
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--constant-run", required=True)
    ap.add_argument("--map-run", required=True)
    ap.add_argument("--exp", default="conditioned.yaml")
    ap.add_argument("--limit", type=int, default=None, help="tests only: the first N papers")
    a = ap.parse_args(argv)
    use_experiment(tr.EXPERIMENT)
    exp_file, cfg = tr.read_config(a.exp)
    inputs = path("data") / "inputs"
    papers = [r for r in read_jsonl(inputs / cfg["eval_pairs"]) if r["group"] == cfg["group"]][:a.limit]
    run_dir = new_run_dir(tr.STUDY, cfg["model"], f"{cfg['tag']}-generate" + (f"-limit{a.limit}" if a.limit else ""))
    settings = {**{k: cfg[k] for k in (*SAME, "eval_epoch", "max_new_tokens", "gen_batch_size", "state_batch_size")},
                "constant_run": a.constant_run, "map_run": a.map_run, "limit": a.limit, "n_papers": len(papers)}
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS)
    if model is None:
        model, tokenizer = load_model(model_spec(cfg["model"])["hf_id"])
    settings = {**settings, **model_identity(model, tokenizer)}
    device = model.get_input_embeddings().weight.device
    constant, csrc, ccard, cfile = load_push(a.constant_run, "constant", cfg, model.config.hidden_size, device)
    mapping, msrc, mcard, mfile = load_push(a.map_run, "map", cfg, model.config.hidden_size, device)
    same_pilot([ccard, mcard], inputs / cfg["eval_pairs"])
    if any(c["settings"].get(k) != settings[k] for c in (ccard, mcard) for k in IDENTITY_KEYS):
        raise RunConfigError("a training ran on another model revision or chat template")
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp_file),
                   inputs=[file_entry(inputs / cfg["eval_pairs"]), cfile, mfile], upstream_runs=[run_ref(csrc), run_ref(msrc)])
    states, _ = question_states(model, tokenizer, [p["x_text"] for p in papers], cfg["state_block"], cfg["push_block"],
                                cfg["state_batch_size"])
    pushes = setting_pushes(papers, states, constant, mapping, cfg["seed"])
    rows = []
    for name in SETTINGS:
        s = pushes[name]
        if not s["rows"]:
            continue
        prompts = [papers[i]["x_text"] for i in s["rows"]]
        steer = None if s["vectors"] is None else Steer(cfg["push_block"] - 1, s["vectors"].float().cpu(), 1.0,
                                                        "p1_and_generated")
        gens = generate_batch(model, tokenizer, prompts, cfg["max_new_tokens"], steer=steer, batch_size=cfg["gen_batch_size"])
        for k, (i, g) in enumerate(zip(s["rows"], gens)):
            rows.append({"paper_id": papers[i]["paper_id"], "setting": name, "text": g.text, "finish_reason": g.finish_reason,
                         "n_tokens": g.n_tokens, "push_norm": 0.0 if s["vectors"] is None else float(s["vectors"][k].norm()),
                         "donor": s.get("donors", [None] * len(s["rows"]))[k]})
    compress_jsonl(write_jsonl(run_dir / "rows.jsonl", rows))
    write_run_card(run_dir, written={"rows": len(rows), "by_setting": {n: sum(r["setting"] == n for r in rows) for n in SETTINGS}})
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), "rows": len(rows)}))
    return run_dir


if __name__ == "__main__":
    main()
