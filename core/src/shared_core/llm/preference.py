"""The preference loss over answer pairs and its token rows, shared by the experiments that train a push against a frozen
model: BiPO (bipo/) and the conditioned study (experimental/conditioned/). Moved here from bipo/src/bipo/train/loss.py and
batches.py (bipo at 9fe2177) unchanged in what they compute, when a second experiment needed them (structure.md
section 6); bipo's own modules are to import these (the bipo session's change).

For one pair (x, y+, y-) and the direction d (+1: the push is added, -1: subtracted):

    reward+ = beta * (log p_{d v}(y+ | x) - log p_0(y+ | x))
    reward- = beta * (log p_{d v}(y- | x) - log p_0(y- | x))
    loss    = -log sigmoid(d * (reward+ - reward-))

log p of an answer is the SUM of its tokens' log probabilities, the end-of-turn token included, the question's tokens not
(Cao et al. 2024, BiPO; their code, bipo_trainer.py:1282). Worked example (beta 0.1): log p of y+ moves from -60 to -50
and of y- from -25 to -28 under +v: reward+ = 1.0, reward- = -0.3, loss = -log sigmoid(1.3) = 0.2410; with d = -1,
-log sigmoid(-1.3) = 1.5410. At no push every pair's loss is log 2 = 0.6931.

The rows: for each pair the question followed by y+, and the question followed by y-, each answer closed with the
end-of-turn token, padded on the right into one batch (the y+ rows first, then the y- rows). Only the answer's tokens and
its end token are scored; the question's tokens and the pads carry the label IGNORE. The question is tokenized alone
and the answer alone, then joined.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .batching import TURN_END_TOKEN, pad_rows, pad_token_id, token_ids

IGNORE = -100            # the label of a token that is not scored (the question, the pads)


def sequence_logps(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """``[B]``: the sum of log p of each row's scored tokens. ``logits`` ``[B, T, V]`` predict the next token, so the
    label of position t is read at logit t - 1; ``labels`` ``[B, T]`` hold IGNORE where a token is not scored. The log
    softmax is taken in float32."""
    labels = labels[:, 1:]
    logp = logits[:, :-1].float().log_softmax(-1)
    scored = labels != IGNORE
    picked = logp.gather(-1, labels.masked_fill(~scored, 0).unsqueeze(-1)).squeeze(-1)
    return (picked * scored).sum(-1)


def rewards(policy: torch.Tensor, reference: torch.Tensor, beta: float) -> torch.Tensor:
    """beta * (log p with the push - log p without it), per row."""
    return beta * (policy - reference)


def bipo_loss(policy_pos: torch.Tensor, policy_neg: torch.Tensor, ref_pos: torch.Tensor, ref_neg: torch.Tensor,
              d: int, beta: float) -> torch.Tensor:
    """``[B]``: each pair's loss (module docstring); ``d`` is +1 or -1, the policy log p computed under d * v."""
    margin = rewards(policy_pos, ref_pos, beta) - rewards(policy_neg, ref_neg, beta)
    return -F.logsigmoid(d * margin)


def agree(margin: torch.Tensor, d: int) -> torch.Tensor:
    """``[B]`` booleans: the push moved the pair the way this step's d asks (d * margin > 0)."""
    return d * margin > 0


def answer_row(tokenizer, question: str, answer: str) -> tuple[list[int], list[int]]:
    """``(input ids, labels)`` of one question followed by one answer and the end-of-turn token."""
    end = tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)
    q, a = token_ids(tokenizer, question), token_ids(tokenizer, answer) + [end]
    return q + a, [IGNORE] * len(q) + a


def pair_batch(tokenizer, pairs: list[dict], device=None) -> dict[str, torch.Tensor]:
    """``input_ids``, ``attention_mask``, ``labels`` (``[2B, T]``): rows 0..B-1 are the pairs' y+ answers, B..2B-1 their
    y- answers; each pair a dict with ``x``, ``y_pos``, ``y_neg``."""
    rows = [answer_row(tokenizer, p["x"], p["y_pos"]) for p in pairs] + \
           [answer_row(tokenizer, p["x"], p["y_neg"]) for p in pairs]
    ids, mask = pad_rows([r[0] for r in rows], pad_token_id(tokenizer), side="right", device=device)
    labels, _ = pad_rows([r[1] for r in rows], IGNORE, side="right", device=device)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}
