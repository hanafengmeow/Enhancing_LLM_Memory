"""The token rows of a batch of pairs: for each pair the question followed by y+, and the question followed by y-, each
answer closed with the end-of-turn token, padded on the right into one batch (the y+ rows first, then the y- rows, as the
authors' concatenated forward, bipo_trainer.py:1284-1335). Only the answer's tokens and its end token are scored; the
question's tokens and the pads carry the label IGNORE.

The question is tokenized alone and the answer alone, then joined, so the question's tokens are exactly those Step 1's
model read (shared_core.llm.batching.token_ids: the text already carries the chat template, no special token is added).
The authors append the end token to every answer (bipo_trainer.py:897-902), and so does this, also to an answer Step 1
cut at 96 tokens. Example: x = "...<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n", y+ = "S. Wu; J. Park" ->
tokens [x..., "S", ".", " Wu", ";", " J", ".", " Park", "<|im_end|>"], labels [IGNORE..., the 8 answer tokens].
"""

from __future__ import annotations

import torch
from shared_core.llm.batching import TURN_END_TOKEN, pad_rows, pad_token_id, token_ids

from .loss import IGNORE


def answer_row(tokenizer, question: str, answer: str) -> tuple[list[int], list[int]]:
    """``(input ids, labels)`` of one question followed by one answer and the end-of-turn token."""
    end = tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)
    q, a = token_ids(tokenizer, question), token_ids(tokenizer, answer) + [end]
    return q + a, [IGNORE] * len(q) + a


def pair_batch(tokenizer, pairs: list[dict], device=None) -> dict[str, torch.Tensor]:
    """``input_ids``, ``attention_mask``, ``labels`` (``[2B, T]``): rows 0..B-1 are the pairs' y+ answers, B..2B-1 their
    y- answers; each pair a dict with ``x``, ``y_pos``, ``y_neg`` (pairs.select_pairs)."""
    rows = [answer_row(tokenizer, p["x"], p["y_pos"]) for p in pairs] + \
           [answer_row(tokenizer, p["x"], p["y_neg"]) for p in pairs]
    ids, mask = pad_rows([r[0] for r in rows], pad_token_id(tokenizer), side="right", device=device)
    labels, _ = pad_rows([r[1] for r in rows], IGNORE, side="right", device=device)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


CAA_UNIT, ALL = "caa_unit", "all"          # the two sets of positions the hidden states' length is measured over


def position_masks(labels: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
    """``[rows, T]`` boolean masks of a batch (pair_batch's labels and attention mask):

    - CAA_UNIT: the last question token and the answer's tokens, without the end-of-turn token: the positions CAA's
      typical norm is taken over (elm.stages.vectors.norms.typical_norm_table: the last prompt token and the answer's
      tokens), here on the teacher-forced y+ and y- answers instead of the model's generated ones;
    - ALL: every real token (question, answer, end token; no pads): where the vector is added.

    Example: question tokens q0..q98, answer "S. Wu" = a0 a1 a2, then <|im_end|>: CAA_UNIT = {q98, a0, a1, a2},
    ALL = {q0..q98, a0, a1, a2, <|im_end|>}."""
    scored = labels != IGNORE                   # the answer's tokens and its end token
    # a position whose next token is scored: the last question token, and every answer token but the end token
    next_scored = torch.cat([scored[:, 1:], torch.zeros_like(scored[:, :1])], dim=1)
    return {CAA_UNIT: next_scored, ALL: attention_mask.bool()}
