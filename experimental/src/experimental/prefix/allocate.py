"""Which prefixes of the bank are continued, by three policies fixed before the run, and the ordinary-sampling budget
that matches the guided arm's cost.

  score    the m prefixes with the highest forward mean (ties: earlier eligible start)
  novelty  prefixes whose first name is unseen in the initial pool first, then the rest; forward mean inside each part
           (the pool-dependent rule: feedback from the model's own first answers). A prefix with no parsable first name
           counts as seen (the fixed fallback)
  random   m prefixes drawn without the score, seeded by the question
Every policy chooses from the same bank, after the same prefix computation, and continues the same number m.
"""

from __future__ import annotations

import random

POLICIES = ("score", "novelty", "random")


def allocate(bank: list[dict], seen: set[str], m: int, seed: int, item_id: str) -> dict:
    """``bank``: rows with "forward_mean", "eligible", "first_key". Returns, per policy, the chosen positions in the
    bank, and how much the novelty rule changed the score rule's choice."""
    if len(bank) < m:
        raise ValueError(f"{item_id}: a bank of {len(bank)} prefixes, {m} to continue")
    order = sorted(range(len(bank)), key=lambda i: (-bank[i]["forward_mean"], bank[i]["eligible"]))
    unseen = [i for i in order if bank[i]["first_key"] is not None and bank[i]["first_key"] not in seen]
    rest = [i for i in order if i not in set(unseen)]
    chosen = {"score": order[:m], "novelty": (unseen + rest)[:m],
              "random": sorted(random.Random(f"{seed}|{item_id}").sample(range(len(bank)), m))}
    return {**chosen, "unseen": len(unseen), "novelty_changed": len(set(chosen["novelty"]) - set(chosen["score"]))}


def matched_budget(samples: list[dict], budget: int) -> tuple[list[dict], int, bool]:
    """Stored ordinary samples taken in order until their cost (prompt + new tokens) reaches ``budget``; returns them,
    their cost, and whether the samples ran out before the budget was reached."""
    taken, cost = [], 0
    for s in samples:
        if cost >= budget:
            break
        taken.append(s)
        cost += s["prompt_tokens"] + s["new_tokens"]
    return taken, cost, cost < budget
