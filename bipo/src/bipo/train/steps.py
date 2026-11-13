"""One optimizer step and one evaluation pass over pairs, on a model with the steering vector attached (vector.attached).

A step (Algorithm 1 lines 3-6; bipo_trainer.py:1367-1451): the batch's reference log p under sign 0 without a
gradient, then its policy log p under sign d with one, the mean BiPO loss, backward into the vector only, the gradient
clipped to its maximum length, one AdamW step and one schedule step. The reference is computed in the same batch as the
policy (the authors load a second copy of the model, train.py:172-175; the same numbers without a second 65 GB copy).

Recorded besides the loss (user, 2026-11-12), never part of it: the KL of the next-token distribution with the push
against without it, over the answers' scored tokens (how much the vector changes the model there, not only the two
lists), and the layer's median hidden-state length over two sets of positions (batches.position_masks), each with the
relative push = the vector's length / it.
"""

from __future__ import annotations

import torch

from .batches import ALL, CAA_UNIT, pair_batch, position_masks
from .loss import IGNORE, agree, bipo_loss, rewards, sequence_logps
from .vector import SteeringVector


def batch_forward(model, tokenizer, vector: SteeringVector, pairs: list[dict], sign: int,
                  measure: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """``(logits, labels)`` of the pairs' batch (batches.pair_batch: y+ rows, then y- rows) under ``sign * v`` (the
    vector must be attached); with ``measure`` the layer's unpushed hidden-state lengths at batches.position_masks'
    positions are added to ``vector.norms``."""
    b = pair_batch(tokenizer, pairs, device=next(model.parameters()).device)
    vector.set_sign(sign)
    vector.masks = position_masks(b["labels"], b["attention_mask"]) if measure else None
    try:
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).logits
    finally:
        vector.set_sign(0)
        vector.masks = None
    return logits, b["labels"]


def relative_norms(v_norm: float, hidden: dict[str, float]) -> dict:
    """The four columns of results.STEP_COLUMNS / EPOCH_COLUMNS: the two median hidden-state lengths and the vector's
    length over each."""
    return {"hidden_norm": hidden[CAA_UNIT], "hidden_norm_all": hidden[ALL],
            "rel_norm": v_norm / hidden[CAA_UNIT], "rel_norm_all": v_norm / hidden[ALL]}


def split(rows: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A batch's per-row values as ``(the y+ rows, the y- rows)``."""
    return rows[:n], rows[n:]


def batch_logps(model, tokenizer, vector: SteeringVector, pairs: list[dict], sign: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(log p(y+), log p(y-))``, each ``[B]``, of the pairs under ``sign * v``."""
    logits, labels = batch_forward(model, tokenizer, vector, pairs, sign)
    return split(sequence_logps(logits, labels), len(pairs))


def token_kl(logits_p: torch.Tensor, logits_q: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(sum, count)`` per row: the KL(p || q) of the next-token distributions summed over the row's scored tokens (the
    positions sequence_logps scores) and their number; p = with the push, q = without it. In float32."""
    scored = labels[:, 1:] != IGNORE
    p = logits_p[:, :-1][scored].float().log_softmax(-1)
    q = logits_q[:, :-1][scored].float().log_softmax(-1)
    per_token = (p.exp() * (p - q)).sum(-1)
    rows = torch.arange(labels.shape[0], device=labels.device).unsqueeze(1).expand_as(scored)[scored]
    total = torch.zeros(labels.shape[0], dtype=per_token.dtype, device=per_token.device).index_add_(0, rows, per_token)
    return total, scored.sum(-1)


def train_step(model, tokenizer, vector: SteeringVector, optimizer, scheduler, pairs: list[dict], d: int,
               beta: float, max_grad_norm: float) -> tuple[dict, list[dict]]:
    """One step on a batch of pairs with direction ``d``; returns the step's row values (results.STEP_COLUMNS but
    step and epoch) and the per-pair rows (results.PAIR_LOG_COLUMNS but step, epoch and d)."""
    n = len(pairs)
    with torch.no_grad():
        ref_logits, labels = batch_forward(model, tokenizer, vector, pairs, 0, measure=True)
        ref_pos, ref_neg = split(sequence_logps(ref_logits, labels), n)
    hidden = vector.median_norms()
    with torch.enable_grad():
        logits, _ = batch_forward(model, tokenizer, vector, pairs, d)
        pol_pos, pol_neg = split(sequence_logps(logits, labels), n)
        losses = bipo_loss(pol_pos, pol_neg, ref_pos, ref_neg, d, beta)
        loss = losses.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_([vector.vec], max_grad_norm)
    lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    with torch.no_grad():
        kl_sum, kl_count = token_kl(logits.detach(), ref_logits, labels)
    del logits, ref_logits
    pol_pos, pol_neg = pol_pos.detach(), pol_neg.detach()
    r_pos, r_neg = rewards(pol_pos, ref_pos, beta), rewards(pol_neg, ref_neg, beta)
    margin = r_pos - r_neg
    row = {"d": d, "lr": lr, "loss": float(loss.detach()), "logp_pos": float(pol_pos.mean()),
           "logp_neg": float(pol_neg.mean()), "ref_logp_pos": float(ref_pos.mean()), "ref_logp_neg": float(ref_neg.mean()),
           "reward_pos": float(r_pos.mean()), "reward_neg": float(r_neg.mean()), "margin": float(margin.mean()),
           "agree": float(agree(margin, d).float().mean()), "margin_positive": float((margin > 0).float().mean()),
           "v_norm": float(vector.vec.detach().norm()), "grad_norm": float(grad_norm),
           "kl": float(kl_sum.sum() / kl_count.sum()), **relative_norms(float(vector.vec.detach().norm()), hidden)}
    per_pair = [{"paper_id": p["paper_id"], "logp_pos": float(a), "logp_neg": float(b), "ref_logp_pos": float(c),
                 "ref_logp_neg": float(e)} for p, a, b, c, e in zip(pairs, pol_pos, pol_neg, ref_pos, ref_neg)]
    return row, per_pair


@torch.no_grad()
def eval_logps(model, tokenizer, vector: SteeringVector, pairs: list[dict], sign: int, batch_size: int,
               with_kl: bool = False) -> list[dict]:
    """Per pair ``{paper_id, logp_pos, logp_neg}`` under ``sign * v``, in batches of ``batch_size`` pairs; with
    ``with_kl`` also ``kl`` (token_kl against no push, over the pair's two answers' scored tokens: one more forward
    without the vector per batch, which also measures the hidden-state lengths into ``vector.norms``; the caller
    reads their pooled medians with ``vector.median_norms()``)."""
    out = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        logits, labels = batch_forward(model, tokenizer, vector, chunk, sign)
        pos, neg = split(sequence_logps(logits, labels), len(chunk))
        rows = [{"paper_id": p["paper_id"], "logp_pos": float(a), "logp_neg": float(b)} for p, a, b in zip(chunk, pos, neg)]
        if with_kl:
            ref_logits, _ = batch_forward(model, tokenizer, vector, chunk, 0, measure=True)
            total, count = token_kl(logits, ref_logits, labels)
            kl_pos, kl_neg = split(total, len(chunk))
            n_pos, n_neg = split(count, len(chunk))
            for r, a, b, c, e in zip(rows, kl_pos, kl_neg, n_pos, n_neg):
                r.update(kl=float((a + b) / (c + e)))
        out += rows
    return out


def eval_summary(reference: list[dict], plus: list[dict], minus: list[dict], beta: float) -> dict:
    """The epoch row's eval columns (results.EPOCH_COLUMNS) from the eval pairs' log p without the vector, under +v and
    under -v (the same pairs in the same order)."""
    ref_pos = torch.tensor([r["logp_pos"] for r in reference], dtype=torch.float64)
    ref_neg = torch.tensor([r["logp_neg"] for r in reference], dtype=torch.float64)
    out = {}
    for name, rows, d in (("plus", plus, 1), ("minus", minus, -1)):
        pos = torch.tensor([r["logp_pos"] for r in rows], dtype=torch.float64)
        neg = torch.tensor([r["logp_neg"] for r in rows], dtype=torch.float64)
        margin = rewards(pos, ref_pos, beta) - rewards(neg, ref_neg, beta)
        out[f"eval_loss_{name}"] = float(bipo_loss(pos, neg, ref_pos, ref_neg, d, beta).mean())
        out[f"eval_agree_{name}"] = float(agree(margin, d).double().mean())
        out[f"eval_dlogp_pos_{name}"] = float((pos - ref_pos).mean())
        out[f"eval_dlogp_neg_{name}"] = float((neg - ref_neg).mean())
    out["eval_loss"] = (out["eval_loss_plus"] + out["eval_loss_minus"]) / 2
    if all("kl" in r for r in plus):
        out["eval_kl_plus"] = sum(r["kl"] for r in plus) / len(plus)
    return out
