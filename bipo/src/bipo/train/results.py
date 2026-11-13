"""What a train run writes and how it is read back: the files, every column with its meaning, the loaders, the README.

    data/runs/train/<date>_<model>_<tag>-L<layer>/
        vectors/vector_ep<k>.pt   the vector after epoch k (float32, as trained: not scaled), k = 1..epochs
        steps.csv                 one row per optimizer step (STEP_COLUMNS)
        epochs.csv                one row per epoch (EPOCH_COLUMNS)
        pairs_log.jsonl           per training pair and step: its four log p (PAIR_LOG_COLUMNS), the raw numbers
        eval_pairs.jsonl          per eval pair: its log p at epoch 0 without the vector and after every epoch under +v and -v
        state.pt                  what a resumed task continues from (the vector, the optimizer, the schedule, the epoch)

The vector files, the csv and the jsonl files are data: they go to Hugging Face, git keeps run.json and README.md.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from shared_core.common.files import read_jsonl
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref

STEP = "train"
VECTORS_DIR = "vectors"
STEPS_FILE, EPOCHS_FILE = "steps.csv", "epochs.csv"
PAIR_LOG_FILE, EVAL_FILE, STATE_FILE = "pairs_log.jsonl", "eval_pairs.jsonl", "state.pt"

STEP_COLUMNS = {
    "step": "the optimizer step, 1 = the first",
    "epoch": "the epoch the step belongs to, 1 = the first",
    "d": "+1: the vector was added this step, -1: subtracted (one draw per batch, Algorithm 1 line 4)",
    "lr": "the learning rate the step used (linear warm-up, then cosine)",
    "loss": "the batch's mean BiPO loss (log 2 = 0.6931 at v = 0)",
    "logp_pos": "mean over the batch of log p(y+) under d * v (sum over the answer's tokens, end token included)",
    "logp_neg": "the same for y-",
    "ref_logp_pos": "mean log p(y+) without the vector, the same batch",
    "ref_logp_neg": "the same for y-",
    "reward_pos": "mean beta * (logp_pos - ref_logp_pos) per pair",
    "reward_neg": "mean beta * (logp_neg - ref_logp_neg) per pair",
    "margin": "mean reward_pos - reward_neg per pair",
    "agree": "share of the batch's pairs with d * margin > 0: the push moved the pair the way d asks (user, 2026-11-12)",
    "margin_positive": "share with margin > 0 whatever d is: the authors' rewards/accuracies (bipo_trainer.py:1430)",
    "v_norm": "the vector's length after the step",
    "grad_norm": "the gradient's length before clipping",
    "kl": "KL(with the push || without it) of the next-token distribution, averaged over the batch's scored answer tokens "
          "(y+ and y- rows): how much d * v changes the model there; recorded, not part of the loss (user, 2026-11-12)",
    "hidden_norm": "the median length of the layer's unpushed output over the batch's last question tokens and answer "
                   "tokens (y+ and y- rows; no end token): the positions of CAA's typical norm, on teacher-forced answers",
    "hidden_norm_all": "the same median over every real token of the batch (question, answer, end token): where v is added",
    "rel_norm": "v_norm / hidden_norm: the push in CAA's unit (CAA's alpha is a share of its typical norm)",
    "rel_norm_all": "v_norm / hidden_norm_all: the push against the states of every position it is added to (mostly "
                    "question tokens: about 99 of 115 a row); not CAA's unit",
}
EPOCH_COLUMNS = {
    "epoch": "the epoch, 1 = the first",
    "step": "the last optimizer step of the epoch",
    "v_norm": "the vector's length at the epoch's end",
    "eval_loss_plus": "mean BiPO loss of the eval pairs under +v (d = +1)",
    "eval_loss_minus": "the same under -v (d = -1)",
    "eval_loss": "the mean of the two: the authors' check on held-out pairs, both directions (bipo_trainer.py:1680-1686)",
    "eval_agree_plus": "share of eval pairs with margin > 0 under +v",
    "eval_agree_minus": "share of eval pairs with margin < 0 under -v",
    "eval_dlogp_pos_plus": "mean change of the eval pairs' log p(y+) under +v against no vector: did +v raise the true list",
    "eval_dlogp_neg_plus": "the same for log p(y-): did +v lower the model's own answer (a loss can improve by this alone)",
    "eval_dlogp_pos_minus": "mean change of log p(y+) under -v",
    "eval_dlogp_neg_minus": "mean change of log p(y-) under -v",
    "eval_kl_plus": "under +v, the mean over the eval pairs of each pair's KL averaged over its two answers' scored "
                    "tokens (each pair counts once; the step's kl weighs every token of the batch alike)",
    "hidden_norm": "the median length of the layer's unpushed output over the eval pairs' last question tokens and "
                   "answer tokens, pooled over all eval pairs (as the step's, CAA's positions)",
    "hidden_norm_all": "the same median over every real token of the eval pairs",
    "rel_norm": "v_norm / hidden_norm: the push in CAA's unit",
    "rel_norm_all": "v_norm / hidden_norm_all; not CAA's unit",
    "best_so_far": "1 when eval_loss is the lowest of the epochs so far (the first epoch: 1), else 0 (user, 2026-11-12)",
    "cos_previous": "cosine of this epoch's vector with the previous epoch's (empty for epoch 1)",
    "cos_caa": "cosine with CAA's mean vector at the same layer (the copied caa_vector input; empty without one)",
}
PAIR_LOG_COLUMNS = ("step", "epoch", "d", "paper_id", "logp_pos", "logp_neg", "ref_logp_pos", "ref_logp_neg")
EVAL_COLUMNS = ("epoch", "sign", "paper_id", "logp_pos", "logp_neg", "kl")   # kl: the sign +1 rows


def vector_file(run_dir: Path, epoch: int) -> Path:
    return Path(run_dir) / VECTORS_DIR / f"vector_ep{epoch}.pt"


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete train run; UpstreamError for another step's run or a run not complete."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there")
    return d


def load_vector(ref: str | Path, epoch: int) -> dict:
    """The saved vector of an epoch: ``{vector, layer, epoch, step, norm}``; the file missing (fetch it from Hugging
    Face) or an epoch the run did not reach is refused."""
    f = vector_file(complete_run_dir(ref), epoch)
    if not f.exists():
        raise UpstreamError(f"{ref}: no vector of epoch {epoch} ({f.name}); fetch the run's data from Hugging Face "
                            f"(python core/scripts/fetch.py --experiment bipo --runs {ref})")
    return torch.load(f, weights_only=True)


def load_steps(ref: str | Path) -> pd.DataFrame:
    return pd.read_csv(complete_run_dir(ref) / STEPS_FILE)


def load_epochs(ref: str | Path) -> pd.DataFrame:
    return pd.read_csv(complete_run_dir(ref) / EPOCHS_FILE)


def load_eval_pairs(ref: str | Path) -> list[dict]:
    return read_jsonl(complete_run_dir(ref) / EVAL_FILE)


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its settings, every file and column."""
    s = card.get("settings") or {}
    lines = [f"# {card.get('run_id')}", "",
             f"BiPO train step (bipo/docs/designdoc.md): one vector at layer {s.get('layer')}, version {s.get('version')} "
             f"(y+ / y-), groups {s.get('groups')}, {s.get('epochs')} epochs, beta {s.get('beta')}; added at every position.",
             "", f"- status: {card.get('status')}; pairs {s.get('n_pairs')} (left out: {s.get('skipped')}); eval pairs "
             f"{s.get('n_eval_pairs')}; best epoch by eval loss: {card.get('best_epoch')}",
             f"- model: {s.get('model')} (revision {s.get('model_revision')}); code commit: {card.get('git_commit')}",
             "- inputs: " + ", ".join(f"{e['file']} ({e['sha256'][:8]})" for e in card.get("inputs", [])), "",
             "## Files", "", "| File | What |", "|---|---|",
             f"| {VECTORS_DIR}/vector_ep<k>.pt | the vector after epoch k: vector (float32), layer, epoch, step, norm |",
             f"| {PAIR_LOG_FILE} | per training pair and step: {', '.join(PAIR_LOG_COLUMNS)} |",
             f"| {EVAL_FILE} | per eval pair: {', '.join(EVAL_COLUMNS)} (sign 0 at epoch 0: no vector) |",
             f"| {STATE_FILE} | the state a resumed task continues from |", "",
             f"## {STEPS_FILE}", "", "| Column | Meaning |", "|---|---|",
             *(f"| {k} | {v} |" for k, v in STEP_COLUMNS.items()), "",
             f"## {EPOCHS_FILE}", "", "| Column | Meaning |", "|---|---|",
             *(f"| {k} | {v} |" for k, v in EPOCH_COLUMNS.items())]
    if card.get("code_changes_accepted"):
        lines += ["", "## Code changes accepted", "",
                  *(f"- {c.get('from')} -> {c.get('to')}: {c.get('reason')}" for c in card["code_changes_accepted"])]
    return "\n".join(lines) + "\n"
