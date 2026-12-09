"""The order-free selector (docs/designdoc.md, evaluate; the user, 2026-12-09: computed at evaluate, a CPU baseline
beside the written choice): of one text's options, the one whose candidates hold the highest forward score, read from
the answer run's stored scores; the choice question is not used.

Two scores, both kept (neither is fixed by a decision): ``forward_sum`` (the log p of the whole candidate, which
favours short candidates) and ``forward_mean`` (that log p per token). An option's score is the best of its
candidates' (one candidate the judge split into several answers gives each of them its score); a tie goes to the
option listed first (more candidates; merge/options.py). A text with no option has no pick.

Example (invented): candidates 0 "Paris" (sum -0.2), 1 "Lyon" (sum -3.1), 2 "It is Lyon, France" (sum -2.5);
options Paris (0) and Lyon (1, 2): by sum Paris (-0.2 against -2.5)."""

from __future__ import annotations

KEYS = ("forward_sum", "forward_mean")


def forward_pick(options: list[dict], candidates: list[dict], key: str) -> dict | None:
    """The option with the highest ``key`` over its candidates (module docstring); None for no option."""
    if key not in KEYS:
        raise ValueError(f"unknown forward score {key!r}: one of {KEYS}")
    best, best_score = None, None
    for o in options:
        s = max(candidates[i][key] for i in o["candidates"])
        if best_score is None or s > best_score:
            best, best_score = o, s
    return best
