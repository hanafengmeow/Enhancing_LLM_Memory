"""The total-probability rule (the user, 2026-11-11: rank by the list's total probability, the sum of its tokens' log
p, not the mean per token): the lists the model itself is most likely to write first, by ``total_logp``, computed here
(``score``) and written for every list by grouping.py. The people's rule of the same name (../people_rankings/) uses
the same ``score`` on the answers that name a person.

- An answer's total log p (``answer_logp``): the sum of its tokens' log p (Step 1's ``token_logp``, the model's own
  distribution before the temperature and the top-p / top-k cut, so sample runs of different temperatures are scored
  on one scale), plus its end token's (``end_logp``) when it stopped: the log of the probability that the model
  writes exactly this answer. An answer cut at the token limit has no end token: its sum is the probability of the
  tokens it wrote.
- ``score`` of some answers: the log of the summed probability of the DISTINCT answers among them (a logsumexp): the
  probability that the model writes one of them. Two answers are one when their tokens are (the same ``token_ids``,
  both stopped or both cut); the earlier one's log p stands for both (the same tokens in another batch give the same
  log p up to the batching noise). So an answer sampled five times counts once: how often an answer was sampled is
  what the count rules measure, and adding it here would count the model's probability twice.
  Example: answers of total log p -12 and -15 (two spellings of one list) and a third equal to the first token for
  token give log(e^-12 + e^-15) = -11.95, not log(2 e^-12 + e^-15).
- Why the sum: it is the probability the model gives the answer itself, the quantity the user asked to rank by; the
  mean per token (probability.py) stays beside it as its own rule. What the sum gives up: every further name
  multiplies in another factor below 1, so of two lists the longer is the less probable unless its names are far more
  certain.
- null when an answer has no log p (a sample run that did not record it); the rule then refuses, and the group step
  refuses it before it starts (pipeline.py).
"""

from __future__ import annotations

import math

NAME = "total_probability"


def answer_logp(row: dict) -> float | None:
    """The total log p of one answer, its end token included when it stopped; None when the row has no log p."""
    if row["token_logp"] is None:
        return None
    return sum(row["token_logp"]) + (row["end_logp"] if row["end_logp"] is not None else 0.0)


def score(rows: list[dict]) -> float | None:
    """The log of the summed probability of the distinct answers among ``rows`` (module docstring); None when one of
    them has no log p."""
    distinct: dict[tuple, float] = {}
    for row in rows:
        logp = answer_logp(row)
        if logp is None:
            return None
        distinct.setdefault((tuple(row["token_ids"]), row["end_logp"] is None), logp)
    top = max(distinct.values())
    return top + math.log(sum(math.exp(x - top) for x in distinct.values()))


def order_key(lst: dict) -> tuple:
    if lst["total_logp"] is None:
        raise ValueError("the total_probability rule needs the answers' log p (token_logp), which this sample run lacks")
    return (-lst["total_logp"], lst["first_sample"])
