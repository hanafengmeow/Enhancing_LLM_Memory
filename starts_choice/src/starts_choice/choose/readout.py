"""The step's model calls: a question's answer as the model writes it, with the read-out of the positions a number is
written at. A number above 9 is two tokens in this tokenizer ("17" = "1", "7"), so one position does not give a
number's probability; ``written_answers`` reads the first position (the pass the written answer starts from) and
``next_tokens`` the position after a given first digit. Rows are token ids.

Restored from the first design (starts_choice/src/starts_choice/answer/generate.py at 4a430b6), unchanged in what
they compute.
"""

from __future__ import annotations

import torch

from shared_core.llm.batching import TURN_END_TOKEN, pad_rows, pad_token_id, position_ids_of, token_ids
from shared_core.llm.generation import decode_rows, stop_token_ids

DIGITS = "0123456789"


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
