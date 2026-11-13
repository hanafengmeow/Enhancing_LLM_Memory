"""One optimizer step and one evaluation pass over pairs, on a model with the steering vector attached (vector.attached).

A step (Algorithm 1 lines 3-6; bipo_trainer.py:1367-1451): the batch's reference log p under sign 0 without a
gradient, then its policy log p under sign d with one, the mean BiPO loss, backward into the vector only, the gradient
clipped to its maximum length, one AdamW step and one schedule step. The reference is computed in the same batch as the
policy (the authors load a second copy of the model, train.py:172-175; the same numbers without a second 65 GB copy).
"""

from __future__ import annotations

import torch

from .batches import pair_batch
from .loss import agree, bipo_loss, rewards, sequence_logps
from .vector import SteeringVector


def batch_logps(model, tokenizer, vector: SteeringVector, pairs: list[dict], sign: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(log p(y+), log p(y-))``, each ``[B]``, of the pairs under ``sign * v`` (the vector must be attached)."""
    b = pair_batch(tokenizer, pairs, device=next(model.parameters()).device)
    vector.set_sign(sign)
    try:
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).logits
    finally:
        vector.set_sign(0)
    logps = sequence_logps(logits, b["labels"])
    return logps[:len(pairs)], logps[len(pairs):]


def train_step(model, tokenizer, vector: SteeringVector, optimizer, scheduler, pairs: list[dict], d: int,
               beta: float, max_grad_norm: float) -> tuple[dict, list[dict]]:
    """One step on a batch of pairs with direction ``d``; returns the step's row values (results.STEP_COLUMNS but
    step and epoch) and the per-pair rows (results.PAIR_LOG_COLUMNS but step, epoch and d)."""
    with torch.no_grad():
        ref_pos, ref_neg = batch_logps(model, tokenizer, vector, pairs, 0)
    with torch.enable_grad():
        pol_pos, pol_neg = batch_logps(model, tokenizer, vector, pairs, d)
        losses = bipo_loss(pol_pos, pol_neg, ref_pos, ref_neg, d, beta)
        loss = losses.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_([vector.vec], max_grad_norm)
    lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    pol_pos, pol_neg = pol_pos.detach(), pol_neg.detach()
    r_pos, r_neg = rewards(pol_pos, ref_pos, beta), rewards(pol_neg, ref_neg, beta)
    margin = r_pos - r_neg
    row = {"d": d, "lr": lr, "loss": float(loss.detach()), "logp_pos": float(pol_pos.mean()),
           "logp_neg": float(pol_neg.mean()), "ref_logp_pos": float(ref_pos.mean()), "ref_logp_neg": float(ref_neg.mean()),
           "reward_pos": float(r_pos.mean()), "reward_neg": float(r_neg.mean()), "margin": float(margin.mean()),
           "agree": float(agree(margin, d).float().mean()), "margin_positive": float((margin > 0).float().mean()),
           "v_norm": float(vector.vec.detach().norm()), "grad_norm": float(grad_norm)}
    per_pair = [{"paper_id": p["paper_id"], "logp_pos": float(a), "logp_neg": float(b), "ref_logp_pos": float(c),
                 "ref_logp_neg": float(e)} for p, a, b, c, e in zip(pairs, pol_pos, pol_neg, ref_pos, ref_neg)]
    return row, per_pair


@torch.no_grad()
def eval_logps(model, tokenizer, vector: SteeringVector, pairs: list[dict], sign: int, batch_size: int) -> list[dict]:
    """Per pair ``{paper_id, logp_pos, logp_neg}`` under ``sign * v``, in batches of ``batch_size`` pairs."""
    out = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        pos, neg = batch_logps(model, tokenizer, vector, chunk, sign)
        out += [{"paper_id": p["paper_id"], "logp_pos": float(a), "logp_neg": float(b)} for p, a, b in zip(chunk, pos, neg)]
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
    out["eval_loss"] = (out["eval_loss_plus"] + out["eval_loss_minus"]) / 2
    return out
