"""The fast-score margins (plan_v3.md section 5), one formula for the two stages that compute them: the label
stage (unsteered, from a gap run's candidate rows) and the steer stage (under every setting). How much likelier
the true names are than the names of the false teams, position by position, from the per-name log p of the
scored positions of each list (names.scored_names: at most LIST_CAP names, never "et al.").

    margins(true, false, author_first, own) -> {MARGIN_KEYS: float}

Worked example. True list log p per name [-1, -2], two false teams [-3, -4] and [-5]: the false mean is -4 at
position 1 and -4 at position 2 (only the first team has a second name), so margin_pos1 = -1 - (-4) = 3,
margin_all = mean(3, 2) = 2.5; the best true author written alone as the first name at -0.5 gives
margin_any_first = -0.5 - (-4) = 3.5; the model's own first name at -2 gives own_margin = -1 - (-2) = 1.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

MARGIN_KEYS = ("margin_pos1", "margin_all", "margin_any_first", "own_margin")


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else math.nan


def false_means(true: Sequence[float], false: Sequence[Sequence[float]]) -> list[float]:
    """At every position of the true list, the mean log p of the false teams that have a name there (NaN where
    none has)."""
    return [_mean([f[k] for f in false if len(f) > k]) for k in range(len(true))]


def margins(true: Sequence[float], false: Sequence[Sequence[float]], author_first: Sequence[float] = (),
            own: float | None = None) -> dict:
    """MARGIN_KEYS of one paper. ``true``: per-name log p of the true list; ``false``: the same of each false
    team; ``author_first``: log p of each true author written alone as the first name; ``own``: log p of the
    model's own first name (None without it). ``margin_pos1`` = true minus false mean at position 1;
    ``margin_all`` = the mean of that difference over the positions where some false team has a name;
    ``margin_any_first`` = the best of ``author_first`` minus the false mean at position 1; ``own_margin`` =
    true position 1 minus ``own``. Every key is NaN when ``true`` or ``false`` is empty (a paper without its
    candidates is not scored), and a key is NaN when its own input is missing."""
    if not true or not false:
        return {k: math.nan for k in MARGIN_KEYS}
    fm = false_means(true, false)
    per_position = [t - f for t, f in zip(true, fm) if not math.isnan(f)]
    return {"margin_pos1": true[0] - fm[0] if not math.isnan(fm[0]) else math.nan,
            "margin_all": _mean(per_position),
            "margin_any_first": max(author_first) - fm[0] if author_first and not math.isnan(fm[0]) else math.nan,
            "own_margin": true[0] - own if own is not None else math.nan}
