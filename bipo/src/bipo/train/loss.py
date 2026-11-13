"""The BiPO loss (Cao et al. 2024, Eq. 3 and Algorithm 1), as the authors' code computes it.

For one pair (x, y+, y-) and the direction d (+1: the vector is added, -1: subtracted):

    reward+ = beta * (log p_{d v}(y+ | x) - log p_0(y+ | x))
    reward- = beta * (log p_{d v}(y- | x) - log p_0(y- | x))
    loss    = -log sigmoid(d * (reward+ - reward-))

log p of an answer is the SUM of its tokens' log probabilities, the end token included, the prompt's tokens not
(CaoYuanpu/BiPO, trl/trainer/bipo_trainer.py:1282 `.sum(-1)`, the per-token mean commented out at :1331; labels of the
prompt masked at :932-939; the logits `(pi_c - pi_r) - (ref_c - ref_r)`, negated for d < 0, at :1134 and :1145-1146;
`-logsigmoid(beta * logits)` at :1153; the batch mean at :1451). Worked example (beta 0.1): log p of y+ moves from -60
to -50 and of y- from -25 to -28 under +v: reward+ = 1.0, reward- = -0.3, loss = -log sigmoid(1.3) = 0.2410; the same
pair with d = -1 (the policy computed under -v) gives -log sigmoid(-1.3) = 1.5410. At v = 0 every pair's loss is
log 2 = 0.6931 for either d.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE = -100            # the label of a token that is not scored (the prompt, the pads): bipo_trainer's label_pad_token_id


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
    if d not in (1, -1):
        raise ValueError(f"d must be +1 or -1, got {d!r}")
    margin = rewards(policy_pos, ref_pos, beta) - rewards(policy_neg, ref_neg, beta)
    return -F.logsigmoid(d * margin)


def agree(margin: torch.Tensor, d: int) -> torch.Tensor:
    """``[B]`` booleans: the push moved the pair the way this step's d asks (d * margin > 0), so that under +v and -v
    alike a higher share is better (user, 2026-11-12; the authors' `rewards/accuracies` counts margin > 0 for either d)."""
    return d * margin > 0
