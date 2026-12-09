"""The step's model calls: a question's answer as the model writes it, with the log probability of each token it
wrote and the read-out of the positions a number is written at. A number above 9 is two tokens in this tokenizer
("17" = "1", "7"), so one position does not give a number's probability; ``written_answers`` reads the first position
(the pass the written answer starts from) and ``next_tokens`` the position after a given first digit. Rows are token
ids. ``word_ids``: the words an experiment reads at the first position beside the digits (the user, 2026-12-08: the
probabilities are stored). The names question (the model writes names, no number; the user, 2026-12-09) reads no
position: ``written_answers`` with ``top`` None gives the written answer and its tokens' log probabilities only.

Restored from the first design (starts_choice/src/starts_choice/answer/generate.py at 4a430b6), unchanged in what
they compute.
"""

from __future__ import annotations

import torch

from shared_core.llm.batching import pad_rows, pad_token_id, position_ids_of, token_ids
from shared_core.llm.generation import FINISH_REASONS, decode_rows, stop_token_ids

from ..common.decoding import GREEDY, turn_end_id, turn_end_ids

DIGITS = "0123456789"
STOP = FINISH_REASONS[0]                     # "stop": the finish reason of an answer the model ended itself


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


def word_ids(tokenizer, words: list[str]) -> dict[str, int]:
    """``{word: its token id}`` for the words read at a first position, each written alone; refused when a word is not
    one token (its probability is then not one position's)."""
    out = {}
    for w in words:
        ids = token_ids(tokenizer, w)
        if len(ids) != 1:
            raise ValueError(f"the word {w!r} is {len(ids)} tokens in this tokenizer, not one")
        out[w] = ids[0]
    return out


def read_out(logps: torch.Tensor, tokenizer, digits: list[int], top: int, words: dict[str, int] | None = None,
             end_id: int | None = None) -> dict:
    """One position's read-out from its log probabilities over the vocabulary: ``digits`` (the log p of the tokens 0..9,
    in that order), ``end`` (the log p of the end-of-turn token ``end_id``; None: common.decoding.turn_end_id of the
    tokenizer, the token the model's chat template writes after an answer) and ``top`` (the ``top`` most likely tokens:
    ``{token_id, text, logp}``, most likely first); with ``words`` (``word_ids``, not empty) also ``words``: the log p
    of each word's token."""
    if not torch.isfinite(logps).all():
        raise ValueError("non-finite log probabilities at a read-out position")
    best = torch.topk(logps, top)
    end_id = turn_end_id(tokenizer) if end_id is None else end_id
    out = {"digits": [float(logps[t]) for t in digits],
           "end": float(logps[end_id]),
           "top": [{"token_id": int(t), "text": tokenizer.decode([int(t)]), "logp": float(v)}
                   for v, t in zip(best.values.tolist(), best.indices.tolist())]}
    return {**out, "words": {w: float(logps[t]) for w, t in words.items()}} if words else out


@torch.no_grad()
def written_answers(model, tokenizer, rows: list[list[int]], max_new_tokens: int, batch_size: int, top: int | None,
                    words: dict[str, int] | None = None) -> list[tuple]:
    """One greedy answer per row with the read-out of its first position and the log probabilities of what it wrote:
    ``(Generated, read_out, token_logps, end_logp)``. The first position's log probabilities are those the answer's
    first token was taken from (the same forward pass); ``top`` None reads no position (the read-out is None: the
    names question) and ``words`` must then be empty; ``token_logps``: the log p of each token of the answer at its
    place; ``end_logp``: that of the end token the model wrote after it (None for an answer cut at
    ``max_new_tokens``); ``words``: as ``read_out``. The log probabilities are over the whole vocabulary, from the
    raw logits of the pass that wrote the token. Decoded with common.decoding.GREEDY whatever the model's
    generation_config holds (code review, 2026-12-09: Qwen2.5-72B's repetition_penalty 1.05 also lowered the option
    numbers already in the prompt); an answer ends at a stop token of the generation_config or any token the chat
    template writes after an answer (common.decoding.turn_end_ids), as the answer step's continuations do."""
    if top is None and words:
        raise ValueError("words are read at the first position, which top None does not read")
    pad_id, stops = pad_token_id(tokenizer), stop_token_ids(model, tokenizer) | turn_end_ids(tokenizer)
    digits = None if top is None else digit_ids(tokenizer)
    end_id = turn_end_id(tokenizer)
    device = model.get_input_embeddings().weight.device
    out = []
    for b in range(0, len(rows), batch_size):
        ids, mask = pad_rows(rows[b:b + batch_size], pad_id, "left", device)
        gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, pad_token_id=pad_id,
                             eos_token_id=sorted(stops), return_dict_in_generate=True, output_logits=True, **GREEDY)
        first = gen.logits[0].float().log_softmax(-1)
        answers = decode_rows(gen.sequences, ids.shape[1], tokenizer, stops)
        new = gen.sequences[:, ids.shape[1]:]                                 # the tokens written, one column a step
        chosen = torch.stack([step.float().log_softmax(-1).gather(1, new[:, t:t + 1])[:, 0]
                              for t, step in enumerate(gen.logits)], dim=1)               # [row][step]
        if not torch.isfinite(chosen).all():                       # a stored log p is never NaN or infinite
            raise ValueError("non-finite log probabilities of written tokens")
        chosen = chosen.tolist()
        for r, a in enumerate(answers):
            if new[r, :a.n_tokens].tolist() != a.token_ids:
                raise ValueError("a written answer's tokens are not the first tokens generated for its row")
            end = chosen[r][a.n_tokens] if a.finish_reason == STOP else None
            read = None if top is None else read_out(first[r], tokenizer, digits, top, words, end_id)
            out.append((a, read, chosen[r][:a.n_tokens], end))
    return out


@torch.no_grad()
def next_tokens(model, tokenizer, rows: list[list[int]], batch_size: int, top: int) -> list[dict]:
    """The read-out (``read_out``) of the position after each row: what the model would write next."""
    pad_id, digits, end_id = pad_token_id(tokenizer), digit_ids(tokenizer), turn_end_id(tokenizer)
    device = model.get_input_embeddings().weight.device
    out = []
    for b in range(0, len(rows), batch_size):
        ids, mask = pad_rows(rows[b:b + batch_size], pad_id, "left", device)
        logps = model(input_ids=ids, attention_mask=mask, position_ids=position_ids_of(mask), use_cache=False,
                      logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
        out += [read_out(logps[r], tokenizer, digits, top, end_id=end_id) for r in range(len(rows[b:b + batch_size]))]
    return out
