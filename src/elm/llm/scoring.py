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

import copy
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

@dataclass
class CandidateScore:
    """One candidate: its tokens, ``log p`` of each given the prompt and the tokens before it, and the
    token span ``[start, end)`` of each name (the ";" after a name belongs to it; an end-of-turn token
    appended by the caller belongs to the last name)."""

    token_ids: list[int]
    token_logp: list[float]
    names: list[tuple[int, int]]
    fallback: bool = False

    @property
    def total(self) -> float:
        return float(sum(self.token_logp))

    @property
    def n_tokens(self) -> int:
        return len(self.token_ids)

    def name_logp(self) -> list[float]:
        """``log p`` of each name (its tokens summed), in list order."""
        return [float(sum(self.token_logp[s:e])) for s, e in self.names]


def name_spans(text: str, offsets: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Token spans of the names of ``"A; B; C"`` from the tokens' character offsets: name k owns every token
    that starts before the end of its ";" (so the ";" goes with the name before it, the space after)."""
    cuts = [i + 1 for i, ch in enumerate(text) if ch == NAME_SEPARATOR]
    owner = [sum(a >= c for c in cuts) for a, _ in offsets]
    spans, j = [], 0
    for k in range(len(cuts) + 1):
        start = j
        while j < len(owner) and owner[j] == k:
            j += 1
        spans.append((start, j))
    return spans


def candidate_offsets(tokenizer, prompt_text: str, prompt_ids: list[int],
                      text: str) -> tuple[list[int], list[tuple[int, int]], bool]:
    """``(ids, character offsets, fallback)`` of a candidate written right after the prompt: the candidate's tokens
    and, per token, its ``[start, end)`` characters within ``text`` (the join rule of the module docstring: the
    prompt's ids must come out unchanged, else the candidate is tokenised apart and ``fallback`` is set)."""
    enc = tokenizer(prompt_text + text, add_special_tokens=False, return_offsets_mapping=True)
    n = len(prompt_ids)
    if enc["input_ids"][:n] == prompt_ids:
        base = len(prompt_text)
        return enc["input_ids"][n:], [(a - base, b - base) for a, b in enc["offset_mapping"][n:]], False
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)   # the join changed the prompt
    return enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]], True


def candidate_tokens(tokenizer, prompt_text: str, prompt_ids: list[int],
                     text: str) -> tuple[list[int], list[tuple[int, int]], bool]:
    """``(ids, name spans, fallback)`` of a candidate written right after the prompt."""
    ids, offsets, fallback = candidate_offsets(tokenizer, prompt_text, prompt_ids, text)
    return ids, name_spans(text, offsets), fallback


def span_tokens(offsets: list[tuple[int, int]], start: int, end: int) -> tuple[int, int] | None:
    """The token span ``[first, last]`` (both included) of the characters ``[start, end)`` from the tokens' character
    offsets: every token whose characters overlap the range (so " Smith" at (2, 8) belongs to the name at (0, 8),
    the ";" at (8, 9) after it does not, and a token that starts before the name but reaches into it is included).
    None when no token overlaps (an empty range, or one outside the text)."""
    hits = [i for i, (a, b) in enumerate(offsets) if a < end and b > start] if end > start else []
    return (hits[0], hits[-1]) if hits else None


@torch.no_grad()
def candidate_logprobs(model, tokenizer, prompt_text: str, candidates: list[str], steer: Steer | None = None,
                       batch_size: int = 8, cache_prompt: bool = True) -> list[CandidateScore]:
    """Score every candidate as the answer to one prompt. The prompt up to the assistant turn is run once
    without a push and its cache is repeated to the rows of each batch; the assistant turn and the
    candidate then run with ``steer``'s push per row (a ``[B, d]`` vector per candidate, so the same
    candidate may appear once per setting). Mode "all" pushes the prompt too, so it runs without the
    cache, like ``cache_prompt=False``. Only the logits of the candidate positions are computed, and
    the log-softmax is taken one row at a time."""
    prompt_ids = token_ids(tokenizer, prompt_text)
    cands = [candidate_tokens(tokenizer, prompt_text, prompt_ids, c) for c in candidates]
    turn = assistant_starts(tokenizer, [prompt_ids])[0]
    cut = turn if cache_prompt and turn > 0 and (steer is None or steer.mode != "all") else 0
    prefix = None
    if cut > 0:
        prefix = model(input_ids=torch.tensor([prompt_ids[:cut]], device=model.device), use_cache=True,
                       logits_to_keep=1).past_key_values
    pad_id, out = pad_token_id(tokenizer), []
    for b in range(0, len(cands), batch_size):
        part = cands[b:b + batch_size]
        rows = [prompt_ids[cut:] + ids for ids, _, _ in part]
        push = steer.rows(b, b + len(part)) if steer is not None else None
        logps = _score_rows(model, rows, [len(ids) for ids, _, _ in part], len(prompt_ids), cut, prefix,
                            push, turn, pad_id)
        out += [CandidateScore(ids, lp, spans, fb) for (ids, spans, fb), lp in zip(part, logps)]
    return out


def _score_rows(model, rows: list[list[int]], n_cand: list[int], n_prompt: int, cut: int, prefix,
                steer: Steer | None, turn: int, pad_id: int) -> list[list[float]]:
    """``log p`` of the candidate tokens of each row (``rows`` = the prompt after ``cut`` + the candidate)."""
    input_ids, mask = pad_rows(rows, pad_id, "right", model.device)
    n_rows, width = input_ids.shape
    position_ids = (torch.arange(width, device=input_ids.device) + cut).expand(n_rows, width)
    first = n_prompt - cut - 1                      # the row index whose logits predict the first candidate token
    if prefix is not None:
        cache = copy.deepcopy(prefix)
        cache.batch_repeat_interleave(n_rows)
        past = {"past_key_values": cache, "use_cache": True}
        mask = torch.cat([torch.ones((n_rows, cut), dtype=mask.dtype, device=mask.device), mask], dim=1)
    else:
        past = {"use_cache": False}
    hook = steer.hook(model, prompt_len=n_prompt, assistant_start=turn) if steer is not None else nullcontext()
    with hook:
        logits = model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids,
                       logits_to_keep=width - first, **past).logits          # [B, width - first, V]
    out = []
    for r, n in enumerate(n_cand):
        if n == 0:
            out.append([])
            continue
        lp = torch.log_softmax(logits[r, :n].float(), dim=-1)               # one row, candidate positions only
        targets = input_ids[r, first + 1:first + 1 + n]
        out.append(lp[torch.arange(n, device=lp.device), targets].tolist())
    return out
