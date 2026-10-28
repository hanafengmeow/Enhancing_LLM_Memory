"""The probability rule (Soft Self-Consistency, Wang et al., ACL 2024): the lists the model itself finds most likely
first, by ``mean_logp``, computed here (``score``) and written for every list by grouping.py.

- An answer's log p: the mean of its tokens' log p (Step 1's ``token_logp``, the model's own distribution before the
  temperature and the top-p / top-k cut), its end token included when it stopped (``end_logp``); an answer cut at the
  token limit has no end token. The mean per token, not the sum, so a long list is not punished for its length.
- A list's ``mean_logp``: the mean of its answers' log p, each answer weighted once (the user, 2026-10-28: Q3). Pooling
  the tokens instead would let the longest answer of a list weigh most. Example: answers of 4 tokens at -1 each and of
  1 token at -4 and an end token at -2 give (-1 + -3) / 2 = -2, not -10 / 6.
- null when an answer of the list has no log p (a sample run that did not record it); the rule then refuses, and the
  group step refuses it before it starts (pipeline.py).
"""

NAME = "probability"


def answer_logp(row: dict) -> float | None:
    """The mean log p per token of one answer, its end token included; None when the row has no log p."""
    logp = row.get("token_logp")
    if logp is None:
        return None
    every = list(logp) + ([row["end_logp"]] if row.get("end_logp") is not None else [])
    return sum(every) / len(every) if every else None


def score(rows: list[dict]) -> float | None:
    """A list's ``mean_logp`` from the rows of the answers that wrote it: the mean of their answer_logp; None when
    one of them has none."""
    logps = [answer_logp(r) for r in rows]
    return None if any(x is None for x in logps) else sum(logps) / len(logps)


def order_key(lst: dict) -> tuple:
    if lst.get("mean_logp") is None:
        raise ValueError("the probability rule needs the answers' log p (token_logp), which this sample run lacks")
    return (-lst["mean_logp"], lst["first_sample"])
