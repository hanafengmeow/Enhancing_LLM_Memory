"""Probabilities read without generating: the letter probabilities of multiple-choice prompts (batched;
``letter_readout_batch`` also keeps each letter token's probability and the top next tokens, and refuses
NaN or infinite values), and the per-token log-probability of candidate answers written after the open question (teacher
forcing), with the prompt's key/value cache built once, unsteered, and shared by every candidate and
every setting of a batch.

Tokens: a candidate is tokenised together with the prompt, and the prompt's own ids must come out
unchanged (else the candidate is tokenised apart and ``fallback`` is set). In "S. Wu; J. Park" the ";"
is its own token and belongs to the name before it; the space belongs to the name after it.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from .batching import assistant_starts, pad_rows, pad_token_id, position_ids_of, token_ids
from .hooks import Steer

NAME_SEPARATOR = ";"


# ── letter probabilities (multiple choice) ───────────────────────────────────

def letter_token_ids(tokenizer, letters) -> dict[str, list[int]]:
    """Token ids for each letter, both as ``"A"`` and ``" A"`` (the first token the assistant produces may
    or may not carry a leading space). Only single-token encodings are kept."""
    out: dict[str, list[int]] = {}
    for letter in letters:
        ids = []
        for variant in (letter, " " + letter):
            enc = tokenizer.encode(variant, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(enc[0])
        if not ids:
            raise ValueError(f"no single-token encoding for letter {letter!r}")
        out[letter] = ids
    return out


class NonFiniteProbabilityError(ValueError):
    """A letter probability or the letter mass is NaN or infinite (broken logits): never scored as an answer."""


@dataclass
class LetterReadout:
    """The next-token distribution at the answer position of one multiple-choice prompt, as stored.

    ``probs``: per letter, the probabilities of its token ids summed ("A" and " A"); ``chosen``: the letter
    with the highest of them; ``mass``: the four summed (close to 1 = the model answers with a letter);
    ``token_probs``: each letter token alone, keyed by its text (``{"A": .., " A": .., ...}``), and
    ``top_tokens``: the ``top_k`` most probable next tokens as ``[token id, text, probability]``, so a low
    mass can be explained (what the model wants to write instead) without a new GPU run. The two
    diagnostic fields are rounded to ``DIAGNOSTIC_DIGITS`` significant digits to keep the rows small."""

    probs: dict[str, float]
    chosen: str
    mass: float
    token_probs: dict[str, float]
    top_tokens: list[list]


DIAGNOSTIC_DIGITS = 6   # significant digits of token_probs and top_tokens (probs and mass are kept as computed)


def _round(x: float) -> float:
    return float(f"{x:.{DIAGNOSTIC_DIGITS}g}")


@torch.no_grad()
def letter_readout_batch(model, tokenizer, prompts: list[str], letters, steer: Steer | None = None,
                         batch_size: int = 8, top_k: int = 5) -> list[LetterReadout]:
    """For each prompt: softmax over the next token, read out as a ``LetterReadout`` (``top_k`` = 0: no
    top tokens). ``steer`` adds its push per row. Raises NonFiniteProbabilityError when a letter
    probability or the mass is not finite: max() over NaN would silently pick the first letter."""
    ids = letter_token_ids(tokenizer, letters)
    texts = {i: tokenizer.decode([i]) for L in letters for i in ids[L]}
    pad_id = pad_token_id(tokenizer)
    out = []
    for b in range(0, len(prompts), batch_size):
        rows = [token_ids(tokenizer, p) for p in prompts[b:b + batch_size]]
        input_ids, mask = pad_rows(rows, pad_id, "left", model.device)
        part = steer.rows(b, b + len(rows)) if steer is not None else None
        hook = (part.hook(model, [len(r) for r in rows], assistant_starts(tokenizer, rows))
                if part is not None else nullcontext())
        with hook:
            logits = model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids_of(mask),
                           use_cache=False, logits_to_keep=1).logits[:, -1].float()
        probs = torch.softmax(logits, dim=-1)
        top = torch.topk(probs, top_k, dim=-1) if top_k else None
        for r in range(len(rows)):
            p = {L: float(probs[r, ids[L]].sum()) for L in letters}
            mass = float(sum(p.values()))
            if not all(math.isfinite(v) for v in (*p.values(), mass)):
                raise NonFiniteProbabilityError(
                    f"prompt {b + r} of the batch call: the letter probabilities {p} (mass {mass}) are not finite "
                    "(NaN or infinite logits): not scored as an answer. Check the dtype, the weights and the batch.")
            tops = ([[int(i), tokenizer.decode([int(i)]), _round(float(v))]
                     for v, i in zip(top.values[r].tolist(), top.indices[r].tolist())] if top is not None else [])
            out.append(LetterReadout(p, max(p, key=p.get), mass,
                                     {texts[i]: _round(float(probs[r, i])) for L in letters for i in ids[L]}, tops))
    return out


def letter_probs_batch(model, tokenizer, prompts: list[str], letters, steer: Steer | None = None,
                       batch_size: int = 8) -> list[tuple[dict[str, float], str]]:
    """For each prompt: the probability mass of each letter's ids summed, and the argmax letter
    (``letter_readout_batch`` without the diagnostics). The masses do not sum to 1 (the rest of the
    vocabulary is left out); close to 1 means the model answers with a letter as asked."""
    return [(r.probs, r.chosen) for r in letter_readout_batch(model, tokenizer, prompts, letters, steer, batch_size, top_k=0)]


def letter_probs(model, tokenizer, prompt_text: str, letters) -> tuple[dict[str, float], str]:
    """One prompt: ``(probs_dict, argmax_letter)`` (the filter stage's MC answer)."""
    return letter_probs_batch(model, tokenizer, [prompt_text], letters)[0]


# ── candidate answers (teacher forcing) ──────────────────────────────────────
