"""The step's model calls on rows of token ids: greedy continuations in left-padded batches, the model's own most
likely answer starts, the log probabilities of a given continuation, and the read-out of a numbered question (the
written answer with the probabilities of the digits at its first position, and the digits after a given first digit).
Rows are ids, not text, so a forced start token is never re-tokenized.

``continue_rows``, ``answer_starts`` and ``score_spans`` are the routes study's (experimental/routes/generate.py,
experimental/reverse_score/continuation.py), unchanged in what they compute; ``written_answers`` and ``next_tokens``
are new with the numbered question (designdoc.md, 2026-11-30).
"""

from __future__ import annotations

import torch

from shared_core.llm.batching import TURN_END_TOKEN, pad_rows, pad_token_id, position_ids_of, token_ids
from shared_core.llm.generation import decode_rows, stop_token_ids

DIGITS = "0123456789"


@torch.no_grad()
def continue_rows(model, tokenizer, rows: list[list[int]], max_new_tokens: int, batch_size: int) -> list:
    """One greedy continuation per row (``Generated``: text, token ids, finish reason)."""
    pad_id, stops = pad_token_id(tokenizer), stop_token_ids(model, tokenizer)
    device = model.get_input_embeddings().weight.device
    out = []
    for b in range(0, len(rows), batch_size):
        ids, mask = pad_rows(rows[b:b + batch_size], pad_id, "left", device)
        gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, pad_token_id=pad_id,
                             eos_token_id=sorted(stops), do_sample=False, temperature=None, top_p=None, top_k=None)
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


def digit_ids(tokenizer) -> list[int]:
    """The token id of each digit 0..9, written alone; refused when a digit is not one token (a number is then not read
    digit by digit)."""
    out = []
    for d in DIGITS:
        ids = token_ids(tokenizer, d)
        if len(ids) != 1:
            raise ValueError(f"the digit {d!r} is {len(ids)} tokens in this tokenizer, not one")
        out.append(ids[0])
    return out


def read_out(logps: torch.Tensor, tokenizer, digits: list[int], top: int) -> dict:
    """One position's read-out from its log probabilities over the vocabulary: ``digits`` (the log p of the tokens 0..9,
    in that order), ``end`` (the log p of the end-of-turn token) and ``top`` (the ``top`` most likely tokens:
    ``{token_id, text, logp}``, most likely first)."""
    if not torch.isfinite(logps).all():
        raise ValueError("non-finite log probabilities at a read-out position")
    best = torch.topk(logps, top)
    return {"digits": [float(logps[t]) for t in digits],
            "end": float(logps[tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)]),
            "top": [{"token_id": int(t), "text": tokenizer.decode([int(t)]), "logp": float(v)}
                    for v, t in zip(best.values.tolist(), best.indices.tolist())]}


@torch.no_grad()
def written_answers(model, tokenizer, rows: list[list[int]], max_new_tokens: int, batch_size: int, top: int) -> list[tuple]:
    """One greedy answer per row with the read-out of its first position: ``(Generated, read_out)``. The first
    position's log probabilities are those the answer's first token was taken from (the same forward pass)."""
    pad_id, stops, digits = pad_token_id(tokenizer), stop_token_ids(model, tokenizer), digit_ids(tokenizer)
    device = model.get_input_embeddings().weight.device
    out = []
    for b in range(0, len(rows), batch_size):
        ids, mask = pad_rows(rows[b:b + batch_size], pad_id, "left", device)
        gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, pad_token_id=pad_id,
                             eos_token_id=sorted(stops), do_sample=False, temperature=None, top_p=None, top_k=None,
                             return_dict_in_generate=True, output_logits=True)
        first = gen.logits[0].float().log_softmax(-1)
        answers = decode_rows(gen.sequences, ids.shape[1], tokenizer, stops)
        out += [(a, read_out(first[r], tokenizer, digits, top)) for r, a in enumerate(answers)]
    return out


@torch.no_grad()
def next_tokens(model, tokenizer, rows: list[list[int]], batch_size: int, top: int) -> list[dict]:
    """The read-out (``read_out``) of the position after each row: what the model would write next."""
    pad_id, digits = pad_token_id(tokenizer), digit_ids(tokenizer)
    device = model.get_input_embeddings().weight.device
    out = []
    for b in range(0, len(rows), batch_size):
        ids, mask = pad_rows(rows[b:b + batch_size], pad_id, "left", device)
        logps = model(input_ids=ids, attention_mask=mask, position_ids=position_ids_of(mask), use_cache=False,
                      logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
        out += [read_out(logps[r], tokenizer, digits, top) for r in range(len(rows[b:b + batch_size]))]
    return out


@torch.inference_mode()
def score_spans(model, tokenizer, spans: list[tuple[str, list[int], list[int]]], *, batch_size: int) -> list[list[float]]:
    """For each ``(example id, prefix ids, target ids)`` the log probability of every target token, in order: prefix
    and target are joined, padded on the right, and only the target positions' logits are read (float32 for the log
    softmax); the first target token is predicted by the last prefix position. Nothing is truncated, and a non-finite
    score is refused."""
    if model.training:
        raise ValueError("score_spans requires model.eval(); dropout would change the measurement")
    device = model.get_input_embeddings().weight.device
    pad = pad_token_id(tokenizer)
    if pad is None:
        raise ValueError("tokenizer has neither a padding nor an EOS token id")
    context_limit = getattr(model.config, "max_position_embeddings", None)
    for example_id, prefix_ids, target_ids in spans:
        if not prefix_ids or not target_ids:
            raise ValueError(f"{example_id}: prefix and target must each contain at least one token")
        total = len(prefix_ids) + len(target_ids)
        if context_limit is not None and total > context_limit:
            raise ValueError(f"{example_id}: {total} tokens exceed context limit {context_limit}; not truncated")
    out = []
    for offset in range(0, len(spans), batch_size):
        part = spans[offset:offset + batch_size]
        ids, mask = pad_rows([p + t for _, p, t in part], pad, side="right", device=device)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=position_ids_of(mask), use_cache=False).logits
        for index, (example_id, prefix_ids, target_ids) in enumerate(part):
            start, count = len(prefix_ids), len(target_ids)
            target_logits = logits[index, start - 1:start + count - 1].float()
            targets = torch.tensor(target_ids, device=target_logits.device, dtype=torch.long)
            logps = target_logits.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)
            if len(logps) != count or not torch.isfinite(logps).all():
                raise ValueError(f"{example_id}: missing or nonfinite log probabilities")
            out.append(logps.cpu().tolist())
        del logits
    return out
