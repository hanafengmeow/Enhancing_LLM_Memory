"""Training a push (pushes.py) against the frozen model with the shared preference loss (shared_core.llm.preference), on
the known build pairs, checked on the known tune pairs after every epoch.

A step: a batch of pairs and a direction d drawn as BiPO draws it (+1 or -1 per batch, seeded); the pairs' reference log p
(no push) are computed once for all pairs before training, so a step is one forward and one backward. The push of a pair
is computed from that pair's question state and added, times d, to both of its rows (y+ and y-) from P1 on. AdamW,
linear warm-up then cosine, gradients clipped: BiPO's settings, the same for both kinds of push.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from transformers import get_cosine_schedule_with_warmup

from shared_core.llm.batching import token_ids
from shared_core.llm.preference import agree, bipo_loss, pair_batch, rewards, sequence_logps

from .model_io import pushed


def select_pairs(rows: list[dict], group: str) -> list[dict]:
    """The usable rewritten pairs of a group: both sides non-empty and different (BiPO's rule), as {paper_id, x, y_pos,
    y_neg}."""
    out = []
    for r in rows:
        pos, neg = r["y_plus_rewritten"], r["y_minus_rewritten"]
        if r["group"] == group and pos.strip() and neg.strip() and pos != neg:
            out.append({"paper_id": r["paper_id"], "x": r["x_text"], "y_pos": pos, "y_neg": neg})
    return out


def batch_logps(model, tokenizer, pairs: list[dict], push: torch.Tensor | None, push_block: int):
    """``(log p(y+), log p(y-))`` of the pairs, with ``push`` (``[B, d]``, already times d) from P1 on, or without."""
    device = model.get_input_embeddings().weight.device
    b = pair_batch(tokenizer, pairs, device=device)
    starts = torch.tensor([len(token_ids(tokenizer, p["x"])) - 1 for p in pairs] * 2)
    if push is None:
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).logits
    else:
        with pushed(model, push_block, torch.cat([push, push]), starts):
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).logits
    lp = sequence_logps(logits, b["labels"])
    del logits
    return lp[:len(pairs)], lp[len(pairs):]


@torch.no_grad()
def reference(model, tokenizer, pairs: list[dict], push_block: int, batch_size: int) -> dict[str, tuple[float, float]]:
    out = {}
    for i in range(0, len(pairs), batch_size):
        part = pairs[i:i + batch_size]
        pos, neg = batch_logps(model, tokenizer, part, None, push_block)
        out.update({p["paper_id"]: (float(a), float(b)) for p, a, b in zip(part, pos, neg)})
    return out


@torch.no_grad()
def evaluate(model, tokenizer, module, states: dict, pairs: list[dict], ref: dict, push_block: int, beta: float,
             batch_size: int) -> tuple[dict, list[dict]]:
    """The epoch's check on held-out pairs: under +push and -push the mean loss and the share that agrees, the mean
    change of log p(y+) and of log p(y-) under +push, the mean push length; and per pair the log p under +push."""
    rows = []
    for i in range(0, len(pairs), batch_size):
        part = pairs[i:i + batch_size]
        v = module(torch.stack([states[p["paper_id"]] for p in part]))
        plus = batch_logps(model, tokenizer, part, v, push_block)
        minus = batch_logps(model, tokenizer, part, -v, push_block)
        for k, p in enumerate(part):
            rows.append({"paper_id": p["paper_id"], "logp_pos": float(plus[0][k]), "logp_neg": float(plus[1][k]),
                         "logp_pos_minus": float(minus[0][k]), "logp_neg_minus": float(minus[1][k]),
                         "push_norm": float(v[k].norm())})
    t = lambda key: torch.tensor([r[key] for r in rows], dtype=torch.float64)                   # noqa: E731
    rp, rn = torch.tensor([ref[r["paper_id"]][0] for r in rows], dtype=torch.float64), \
        torch.tensor([ref[r["paper_id"]][1] for r in rows], dtype=torch.float64)
    out = {}
    for name, pos, neg, d in (("plus", t("logp_pos"), t("logp_neg"), 1), ("minus", t("logp_pos_minus"), t("logp_neg_minus"), -1)):
        margin = rewards(pos, rp, beta) - rewards(neg, rn, beta)
        out[f"eval_loss_{name}"] = float(bipo_loss(pos, neg, rp, rn, d, beta).mean())
        out[f"eval_agree_{name}"] = float(agree(margin, d).double().mean())
    out.update({"eval_dlogp_pos": float((t("logp_pos") - rp).mean()), "eval_dlogp_neg": float((t("logp_neg") - rn).mean()),
                "eval_push_norm": float(t("push_norm").mean())})
    return out, rows


def train(model, tokenizer, module, states: dict, pairs: list[dict], eval_pairs: list[dict], cfg: dict,
          on_epoch) -> list[dict]:
    """Train ``module`` for cfg["epochs"] epochs; after each, ``on_epoch(epoch, summary, eval_rows)`` (the caller
    saves). Returns the epoch rows."""
    device = model.get_input_embeddings().weight.device
    module.to(device)
    ref = reference(model, tokenizer, pairs + eval_pairs, cfg["push_block"], cfg["eval_batch_size"])
    opt = torch.optim.AdamW(module.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["adam_betas"]),
                            eps=cfg["adam_epsilon"], weight_decay=cfg["weight_decay"])
    per_epoch = math.ceil(len(pairs) / cfg["batch_size"])
    sched = get_cosine_schedule_with_warmup(opt, cfg["warmup_steps"], per_epoch * cfg["epochs"])
    epochs = []
    for epoch in range(1, cfg["epochs"] + 1):
        order = np.random.default_rng([cfg["seed"], epoch]).permutation(len(pairs))
        ds = np.random.default_rng([cfg["seed"], epoch, 1]).choice([-1, 1], size=per_epoch)
        losses = []
        for s in range(per_epoch):
            part = [pairs[i] for i in order[s * cfg["batch_size"]:(s + 1) * cfg["batch_size"]]]
            d = int(ds[s])
            v = module(torch.stack([states[p["paper_id"]] for p in part]))
            pos, neg = batch_logps(model, tokenizer, part, d * v, cfg["push_block"])
            rp = torch.tensor([ref[p["paper_id"]][0] for p in part], device=pos.device)
            rn = torch.tensor([ref[p["paper_id"]][1] for p in part], device=pos.device)
            loss = bipo_loss(pos, neg, rp, rn, d, cfg["beta"]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), cfg["max_grad_norm"])
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        module.eval()
        summary, rows = evaluate(model, tokenizer, module, states, eval_pairs, ref, cfg["push_block"], cfg["beta"],
                                 cfg["eval_batch_size"])
        module.train()
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **summary}
        epochs.append(row)
        on_epoch(epoch, row, rows)
    return epochs
