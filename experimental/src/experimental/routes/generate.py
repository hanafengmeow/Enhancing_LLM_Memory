"""Generation on rows of token ids: greedy or sampled continuations in left-padded batches, and the model's own most
likely answer starts. Rows are ids, not text, so a forced start token is never re-tokenized.

Sampling here is the study's own (shared_core has greedy decoding only): temperature, top_p and top_k as given,
seeded once per batch, so a run is repeatable at the same batch size and order.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from shared_core.llm.batching import pad_rows, pad_token_id, position_ids_of
from shared_core.llm.generation import decode_rows, stop_token_ids


@dataclass
class Sampling:
    temperature: float
    top_p: float
    top_k: int


@torch.no_grad()
def continue_rows(model, tokenizer, rows: list[list[int]], max_new_tokens: int, batch_size: int,
                  sampling: Sampling | None = None, seed: int | None = None) -> list:
    """One continuation per row (``Generated``: text, token ids, finish reason), greedy without ``sampling``."""
    if sampling is not None and seed is None:
        raise ValueError("sampling needs a seed")
    pad_id, stops = pad_token_id(tokenizer), stop_token_ids(model, tokenizer)
    device = model.get_input_embeddings().weight.device
    out = []
    for b in range(0, len(rows), batch_size):
        part = rows[b:b + batch_size]
        ids, mask = pad_rows(part, pad_id, "left", device)
        kw = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        if sampling is not None:
            torch.manual_seed(seed + b)
            kw = dict(do_sample=True, temperature=sampling.temperature, top_p=sampling.top_p, top_k=sampling.top_k)
        gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, pad_token_id=pad_id,
                             eos_token_id=sorted(stops), **kw)
        out += decode_rows(gen, ids.shape[1], tokenizer, stops)
    return out


@torch.no_grad()
def answer_starts(model, tokenizer, rows: list[list[int]], k: int, batch_size: int) -> list[list[dict]]:
    """For each prompt row, the ``k`` most likely first answer tokens that differ as text (stripped, lower case),
    leaving out stop tokens and tokens that are only white space: ``{"token_id", "text", "logp", "rank"}``, rank 1 =
    the most likely token of the whole vocabulary."""
    pad_id, stops = pad_token_id(tokenizer), stop_token_ids(model, tokenizer)
    device = model.get_input_embeddings().weight.device
    out = []
    for b in range(0, len(rows), batch_size):
        part = rows[b:b + batch_size]
        ids, mask = pad_rows(part, pad_id, "left", device)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=position_ids_of(mask), use_cache=False,
                       logits_to_keep=1).logits[:, -1].float()
        logps = logits.log_softmax(-1)
        if not torch.isfinite(logps).all():
            raise ValueError("non-finite first-token log probabilities")
        order = torch.argsort(logps, dim=-1, descending=True)
        for r in range(len(part)):
            chosen, seen = [], set()
            for rank, t in enumerate(order[r].tolist(), start=1):
                if t in stops:
                    continue
                text = tokenizer.decode([t])
                key = text.strip().lower()
                if not key or key in seen:
                    continue
                seen.add(key)
                chosen.append({"token_id": t, "text": text, "logp": float(logps[r, t]), "rank": rank})
                if len(chosen) == k:
                    break
            out.append(chosen)
    return out
