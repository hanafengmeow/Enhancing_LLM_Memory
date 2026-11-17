"""The train step of BiPO (bipo/docs/designdoc.md): ``run_train`` reads the experiment file and the copied inputs (the
training pairs, the eval pairs, CAA's vector for the cosine), trains one vector at one layer for the set number of
epochs (steps.train_step), and after every epoch saves the vector, checks it on the eval pairs under +v and -v, and
saves the state a resumed task continues from. One run = one version x one layer: ``data/runs/train/<date>_<model>_<tag>
-L<layer>/``. The training follows the authors' settings, all in the experiment file (appendix A.3 and train.py):
zero start, AdamW (betas and epsilon as transformers' defaults the authors used), linear warm-up then cosine, the
gradient clipped to length 1, one d per batch, the data reshuffled every epoch.

Determinism: epoch k's pair order and its d draws come from the seed and k alone, so a task that resumes at epoch k
continues exactly as one uninterrupted run would (tests/train/test_pipeline.py).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import yaml
from shared_core.common.config import ConfigError, check_keys, model_spec, path
from shared_core.common.files import (jsonl_line, read_jsonl, read_jsonl_resume, save_tensor_atomic, sha256_file, write_jsonl,
                                      write_text_atomic)
from shared_core.common.runs import (COMPLETE, STARTED, check_settings, default_tag, experiment_entry, file_entry,
                                     finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity
from transformers import get_cosine_schedule_with_warmup

from .pairs import read_pairs, select_pairs
from .results import (EPOCH_COLUMNS, EPOCHS_FILE, EVAL_FILE, PAIR_LOG_FILE, STATE_FILE, STEP, STEP_COLUMNS, STEPS_FILE,
                      VECTORS_DIR, run_readme, vector_file)
from .steps import eval_logps, eval_summary, relative_norms, train_step
from .tracking import Tracker, check_wandb, keep_rows
from .vector import SteeringVector, attached, freeze

FOLDER = Path(__file__).resolve().parents[3]                 # bipo/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"
KEYS = ("description", "step", "model", "tag", "pairs", "eval_pairs", "caa_vector", "groups", "eval_groups", "version",
        "layer", "positions", "beta", "learning_rate", "weight_decay", "adam_betas", "adam_epsilon", "warmup_steps",
        "max_grad_norm", "batch_size", "eval_batch_size", "epochs", "seed", "wandb")
POSITIONS = ("all",)                                          # every position (user, 2026-11-12); no other mode is coded


def experiment_file(name: str | Path) -> Path:
    p = Path(name)
    if p.is_file():
        return p.resolve()
    if (EXPERIMENTS_DIR / p).is_file():           # a name, or <sub-folder>/<name> (all_build/: user, 2026-11-17)
        return EXPERIMENTS_DIR / p
    raise ConfigError(f"no experiment file {name} (nor {EXPERIMENTS_DIR / p})")


def load_experiment(name: str | Path) -> dict:
    """Every key of KEYS present and none other (no default in code), each checked; returns them with ``file``."""
    file = experiment_file(name)
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(exp, KEYS, file.name)
    missing = [k for k in KEYS if k not in exp]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    if exp["step"] != STEP:
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {STEP!r} step")
    if exp["positions"] not in POSITIONS:
        raise ConfigError(f"{file.name}: positions must be one of {POSITIONS}")
    for k in ("groups", "eval_groups"):
        if not (isinstance(exp[k], list) and exp[k] and all(isinstance(g, str) for g in exp[k])):
            raise ConfigError(f"{file.name}: {k} must be a non-empty list of groups, e.g. [known]")
    for k in ("layer", "warmup_steps", "batch_size", "eval_batch_size", "epochs", "seed"):
        if not isinstance(exp[k], int) or isinstance(exp[k], bool) or exp[k] < (0 if k in ("layer", "warmup_steps", "seed") else 1):
            raise ConfigError(f"{file.name}: {k} must be a whole number (at least 1 for counts)")
    for k in ("beta", "learning_rate", "weight_decay", "adam_epsilon", "max_grad_norm"):
        if not isinstance(exp[k], (int, float)) or isinstance(exp[k], bool) or exp[k] < 0:
            raise ConfigError(f"{file.name}: {k} must be a number >= 0")
    if not (isinstance(exp["adam_betas"], list) and len(exp["adam_betas"]) == 2):
        raise ConfigError(f"{file.name}: adam_betas must be [beta1, beta2]")
    check_wandb(exp["wandb"], file.name)
    model_spec(exp["model"])
    return {**exp, "file": file}


def input_file(name: str) -> Path:
    """A copied input under data/inputs/ (data.md: never another folder's data)."""
    return path("data") / "inputs" / name


def epoch_plan(n: int, batch_size: int, seed: int, epoch: int) -> list[tuple[list[int], int]]:
    """``[(pair indexes, d), ...]``: epoch ``epoch``'s batches in order, from the seed and the epoch alone."""
    order = np.random.default_rng([seed, epoch]).permutation(n)
    batches = [order[i:i + batch_size].tolist() for i in range(0, n, batch_size)]
    ds = np.random.default_rng([seed, epoch, 1]).choice([-1, 1], size=len(batches))
    return list(zip(batches, (int(d) for d in ds)))


def cosine(a: torch.Tensor | None, b: torch.Tensor | None) -> float | None:
    if a is None or b is None or a.norm() == 0 or b.norm() == 0:
        return None
    return float(torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=0))


def keep_jsonl(file: Path, column: str, upto: int) -> None:
    """Keep the complete rows with ``column`` at most ``upto`` (a killed task's torn last line is cut off first)."""
    if file.exists():
        write_jsonl(file, [r for r in read_jsonl_resume(file) if r[column] <= upto])


def run_train(exp_name: str | Path, layer: int | None = None, limit: int | None = None, tag: str | None = None,
              accept_code_change: str | None = None, model=None, tokenizer=None, wandb_module=None) -> Path:
    """Train (module docstring). ``layer`` overrides the file's layer; ``limit`` keeps the first N training pairs (tag
    ``<tag>-smoke<N>``). ``model``/``tokenizer``: the tests' (None: models.yaml's model, loaded). The same command
    on a complete run does nothing; on a run that stopped, it continues after the last finished epoch."""
    exp = load_experiment(exp_name)
    layer = exp["layer"] if layer is None else int(layer)
    files = {k: input_file(exp[k]) for k in ("pairs", "eval_pairs")}
    caa_file = input_file(exp["caa_vector"]) if exp["caa_vector"] else None
    pairs, skipped = select_pairs(read_pairs(files["pairs"]), exp["groups"], exp["version"])
    eval_pairs, eval_skipped = select_pairs(read_pairs(files["eval_pairs"]), exp["eval_groups"], exp["version"])
    if limit is not None:
        default_tag(limit)
        pairs = pairs[:limit]
    run_tag = f"{tag or exp['tag']}-L{layer}" + ("" if limit is None else f"-{default_tag(limit)}")
    run_dir = new_run_dir(STEP, exp["model"], run_tag)
    settings = {**{k: exp[k] for k in KEYS if k not in ("description", "step", "tag", "layer")}, "layer": layer,
                "limit": limit, "n_pairs": len(pairs), "skipped": skipped, "n_eval_pairs": len(eval_pairs),
                "eval_skipped": eval_skipped,
                **{f"{k}_sha256": sha256_file(f) for k, f in files.items()},
                "caa_vector_sha256": sha256_file(caa_file) if caa_file else None}
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)

    if model is None:
        model, tokenizer = load_model(model_spec(exp["model"])["hf_id"])
    identity = model_identity(model, tokenizer)
    stored = (read_run_card(run_dir) or {}).get("settings") or {}
    changed = [k for k in IDENTITY_KEYS if k in stored and stored[k] != identity[k]]
    if changed:
        raise ConfigError(f"{run_ref(run_dir)} was begun with other {changed}: use a new --tag")
    settings.update(identity)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[file_entry(f) for f in (*files.values(), *([caa_file] if caa_file else []))],
                   expected={"epochs": exp["epochs"]}, upstream_runs=[])
    freeze(model)
    model.eval()
    vector = SteeringVector(model.config.hidden_size).to(next(model.parameters()).device)
    optimizer = torch.optim.AdamW([vector.vec], lr=exp["learning_rate"], betas=tuple(exp["adam_betas"]),
                                  eps=exp["adam_epsilon"], weight_decay=exp["weight_decay"])
    steps_per_epoch = math.ceil(len(pairs) / exp["batch_size"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, exp["warmup_steps"], steps_per_epoch * exp["epochs"])
    start, step = 1, 0
    if (run_dir / STATE_FILE).exists():
        state = torch.load(run_dir / STATE_FILE, weights_only=False)
        vector.vec.data.copy_(state["vector"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, step = state["epoch"] + 1, state["step"]
    for f, col, upto in ((STEPS_FILE, "step", step), (EPOCHS_FILE, "epoch", start - 1)):
        keep_rows(run_dir / f, col, upto)
    keep_jsonl(run_dir / PAIR_LOG_FILE, "step", step)
    keep_jsonl(run_dir / EVAL_FILE, "epoch", start - 1)
    (run_dir / VECTORS_DIR).mkdir(exist_ok=True)

    caa = torch.load(caa_file, weights_only=False)["vector"][layer].float() if caa_file else None
    tracker = Tracker({"steps": (run_dir / STEPS_FILE, STEP_COLUMNS), "epochs": (run_dir / EPOCHS_FILE, EPOCH_COLUMNS)},
                      exp["wandb"], run_dir.name, settings, wandb_module=wandb_module)
    with attached(model, layer, vector):
        if start == 1:
            write_jsonl(run_dir / EVAL_FILE, [{"epoch": 0, "sign": 0, **r} for r in
                                              eval_logps(model, tokenizer, vector, eval_pairs, 0, exp["eval_batch_size"])])
        evals = read_jsonl(run_dir / EVAL_FILE)
        reference = [{k: r[k] for k in ("paper_id", "logp_pos", "logp_neg")} for r in evals if r["epoch"] == 0]
        previous = torch.load(vector_file(run_dir, start - 1), weights_only=True)["vector"] if start > 1 else None
        best = best_eval_loss(run_dir / EPOCHS_FILE)
        for epoch in range(start, exp["epochs"] + 1):
            for idx, d in epoch_plan(len(pairs), exp["batch_size"], exp["seed"], epoch):
                step += 1
                row, per_pair = train_step(model, tokenizer, vector, optimizer, scheduler, [pairs[i] for i in idx], d,
                                           exp["beta"], exp["max_grad_norm"])
                tracker.log("steps", [{"step": step, "epoch": epoch, **row}])
                write_jsonl_append(run_dir / PAIR_LOG_FILE, [{"step": step, "epoch": epoch, "d": d, **r} for r in per_pair])
            current = vector.vec.detach().cpu().clone()
            save_tensor_atomic(vector_file(run_dir, epoch), {"vector": current, "layer": layer, "epoch": epoch,
                                                              "step": step, "norm": float(current.norm())})
            plus = eval_logps(model, tokenizer, vector, eval_pairs, 1, exp["eval_batch_size"], with_kl=True)
            minus = eval_logps(model, tokenizer, vector, eval_pairs, -1, exp["eval_batch_size"])
            write_jsonl_append(run_dir / EVAL_FILE, [{"epoch": epoch, "sign": s, **r}
                                                     for s, rows in ((1, plus), (-1, minus)) for r in rows])
            summary = eval_summary(reference, plus, minus, exp["beta"])
            tracker.log("epochs", [{"epoch": epoch, "step": step, "v_norm": float(current.norm()), **summary,
                                    **relative_norms(float(current.norm()), vector.median_norms()),
                                    "best_so_far": new_best(summary["eval_loss"], best),
                                    "cos_previous": cosine(current, previous), "cos_caa": cosine(current, caa)}])
            best = summary["eval_loss"] if best is None else min(best, summary["eval_loss"])
            previous = current
            save_tensor_atomic(run_dir / STATE_FILE, {"vector": current, "optimizer": optimizer.state_dict(),
                                                      "scheduler": scheduler.state_dict(), "epoch": epoch, "step": step})
    tracker.finish()
    return complete(run_dir, exp)


def new_best(loss: float, best: float | None) -> int:
    """1 when ``loss`` is below every earlier epoch's (``best``, None before the first epoch), else 0."""
    return int(best is None or loss < best)


def best_eval_loss(epochs_file: Path) -> float | None:
    """The lowest eval_loss of the epochs already recorded (a resumed run's), None before the first epoch."""
    if not epochs_file.exists():
        return None
    import pandas as pd
    losses = pd.read_csv(epochs_file)["eval_loss"]
    return float(losses.min()) if len(losses) else None


def write_jsonl_append(file: Path, rows: list[dict]) -> None:
    """Append complete lines (a torn tail of a killed task is cut by keep_jsonl's rewrite on resume)."""
    with open(file, "a", encoding="utf-8") as f:
        f.writelines(jsonl_line(r) for r in rows)


def complete(run_dir: Path, exp: dict) -> Path:
    """Record the epochs written and the best epoch by eval loss (the lowest mean of the +v and -v losses), then the
    README, then status complete."""
    import pandas as pd
    epochs = pd.read_csv(run_dir / EPOCHS_FILE)
    if len(epochs) != exp["epochs"] or not all(vector_file(run_dir, k).exists() for k in range(1, exp["epochs"] + 1)):
        raise RuntimeError(f"{run_ref(run_dir)}: {len(epochs)} epoch rows for {exp['epochs']} epochs; not complete")
    best = int(epochs.loc[epochs["eval_loss"].idxmin(), "epoch"])
    card = write_run_card(run_dir, written={"epochs": len(epochs)}, best_epoch=best)
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(f"[{STEP}] {run_ref(run_dir)} complete: {len(epochs)} epochs, best by eval loss {best}")
    return run_dir
