"""Both readouts of a batch of questions from ONE greedy generation (the user, 2026-10-28: the question is read once, and
the letter probabilities and the answer are recorded while the model answers).

The model reads each question once (``generate``, greedy, left-padded batch, stopping at the model's end tokens, as
shared_core.llm.generation does); ``output_logits`` keeps the raw logits of every generated step, and the first step's
are the next-token distribution at the answer position, the same numbers a separate forward pass gives (the tests
check it to 1e-5). From them, per row, as shared_core.llm.scoring.letter_readout_batch reads a forward pass: each
letter's probability ("A" and " A" summed), the most likely letter, the letters' mass, each letter token alone (6
significant digits) and the ``top_k`` most probable next tokens; a NaN or infinite letter probability is refused. The
generated tokens are decoded and cut at the first end token by shared_core.llm.generation.decode_rows.

The per-row readout repeats what letter_readout_batch does with its own forward pass (core/ has no function that
reads a given probability row); it moves into core/ when a second experiment needs it (structure.md section 6).
"""

from __future__ import annotations

import math

import torch
from shared_core.llm.batching import pad_rows, pad_token_id, token_ids
from shared_core.llm.generation import Generated, decode_rows, stop_token_ids
from shared_core.llm.scoring import (DIAGNOSTIC_DIGITS, LetterReadout, NonFiniteProbabilityError,
                                     letter_token_ids)


def _round(x: float) -> float:
    return float(f"{x:.{DIAGNOSTIC_DIGITS}g}")


@torch.no_grad()
def read_and_answer(model, tokenizer, prompts: list[str], letters, max_new_tokens: int,
                    top_k: int) -> list[tuple[LetterReadout, Generated]]:
    """For each prompt (one batch): the letter readout at the answer position and the greedy answer, from one
    ``generate`` call (module docstring)."""
    ids = letter_token_ids(tokenizer, letters)
    texts = {i: tokenizer.decode([i]) for L in letters for i in ids[L]}
    pad_id, stops = pad_token_id(tokenizer), stop_token_ids(model, tokenizer)
    input_ids, mask = pad_rows([token_ids(tokenizer, p) for p in prompts], pad_id, "left", model.device)
    gen = model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
                         temperature=None, top_p=None, top_k=None, pad_token_id=pad_id, eos_token_id=sorted(stops),
                         output_logits=True, return_dict_in_generate=True)
    probs = torch.softmax(gen.logits[0].float(), dim=-1)          # the first generated step: the answer position
    top = torch.topk(probs, top_k, dim=-1) if top_k else None
    answers = decode_rows(gen.sequences, input_ids.shape[1], tokenizer, stops)
    out = []
    for r, answer in enumerate(answers):
        p = {L: float(probs[r, ids[L]].sum()) for L in letters}
        mass = float(sum(p.values()))
        if not all(math.isfinite(v) for v in (*p.values(), mass)):
            raise NonFiniteProbabilityError(f"prompt {r} of the batch: the letter probabilities {p} are not finite")
        tops = ([[int(i), tokenizer.decode([int(i)]), _round(float(v))]
                 for v, i in zip(top.values[r].tolist(), top.indices[r].tolist())] if top is not None else [])
        read = LetterReadout(p, max(p, key=p.get), mass,
                             {texts[i]: _round(float(probs[r, i])) for L in letters for i in ids[L]}, tops)
        out.append((read, answer))
    return out
