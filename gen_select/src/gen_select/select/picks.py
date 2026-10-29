"""The two picks of one paper from its answered orders (gen_select/docs/designdoc.md, Step 3), CPU only.

- Pick by probability: for each option, the mean over the orders of the probability of the letter it stood at; the
  option with the highest mean (a tie: the one higher in the rule's order, i.e. earlier in ``options``).
- Pick by generation: for each option, the orders whose generated answer's letter was the one it stood at; the option
  chosen in most orders (a tie: the one higher in the rule's order); None when no order gave a letter.
- A paper with one list gets no question: both picks are that list. A paper whose answers named nobody has no list:
  no pick.
Example, options [7, 2, 5] (list ids in rank order), 3 orders: mean probabilities 0.5, 0.3, 0.2 and votes 1, 2, 0
give pick_prob 7 and pick_gen 2: the two picks can differ even when every answer is a letter (a mean of
probabilities against a count of most likely letters).
"""

from __future__ import annotations


def pick_of(options: list[int], rows: list[dict]) -> dict:
    """``{"asked", "mean_prob", "votes", "pick_prob", "pick_gen"}`` of one paper: ``options`` its list ids in rank
    order, ``rows`` its answered orders (results.CHOICE_COLUMNS), one per order of a paper with 2+ options."""
    if len(options) < 2:
        only = options[0] if options else None
        return {"asked": False, "mean_prob": None, "votes": None, "pick_prob": only, "pick_gen": only}
    if sorted(r["order"] for r in rows) != list(range(len(options))):   # kept for Step 4, which may call it on rows it reads
        raise ValueError(f"orders {sorted(r['order'] for r in rows)} for {len(options)} options")
    prob = {i: 0.0 for i in options}
    votes = {i: 0 for i in options}
    for r in rows:
        for letter, list_id in zip(r["letters"], r["shown"]):
            prob[list_id] += r["letter_probs"][letter] / len(rows)
            votes[list_id] += r["generated_letter"] == letter
    rank = {i: n for n, i in enumerate(options)}
    pick_prob = min(options, key=lambda i: (-prob[i], rank[i]))
    pick_gen = min(options, key=lambda i: (-votes[i], rank[i])) if any(votes.values()) else None
    return {"asked": True, "mean_prob": [prob[i] for i in options], "votes": [votes[i] for i in options],
            "pick_prob": pick_prob, "pick_gen": pick_gen}
