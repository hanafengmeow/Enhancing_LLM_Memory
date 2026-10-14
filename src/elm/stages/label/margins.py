"""The fast-score margins of one paper from a gap run's candidate rows (plan_v3.md section 5):
how much likelier the true names are than the names of 19 real teams, position by position. The
positions read are the scored names of a list (``names.scored_names``: the first LIST_CAP, never
"et al."), the same rule the gap stage records and the steer score applies."""

from __future__ import annotations

import math

from ...authorship.names import scored_names
from .results import AUTHOR_FIRST_KIND, N_FALSE_CANDIDATES, OWN_FIRST_CANDIDATE, TRUE_CANDIDATE

MARGIN_KEYS = ("margin_pos1", "margin_all", "margin_any_first", "own_margin")
NO_MARGINS = {k: math.nan for k in MARGIN_KEYS}


def _logp(row: dict) -> list[float]:
    """The per-name log p of the scored positions of a candidate row."""
    return [float(x) for x in scored_names(row.get("per_name_logp") or [])]


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else math.nan


def paper_margins(rows: list[dict]) -> dict:
    """``margin_pos1``: log p of the true first author minus the mean over the false teams of their
    first author's log p. ``margin_all``: the same at every position of the true list, averaged.
    ``margin_any_first``: the best true author written alone as the first name (rows of kind
    ``author_first``), minus the same false mean; NaN without such rows. ``own_margin``: log p of the
    true first author minus log p of the model's own first name (candidate -1); NaN without it.
    Everything is NaN when the true list or the false teams are missing."""
    kinds = {}
    for r in rows:
        kinds.setdefault(r.get("kind") or "list", []).append(r)
    lists = {int(r["candidate_index"]): _logp(r) for r in kinds.get("list", [])}
    true = lists.get(TRUE_CANDIDATE)
    false = [lists[i] for i in range(1, N_FALSE_CANDIDATES + 1) if lists.get(i)]
    if not true or not false:
        return dict(NO_MARGINS)
    false_mean = [_mean([f[k] for f in false if len(f) > k]) for k in range(len(true))]
    per_position = [true[k] - false_mean[k] for k in range(len(true)) if not math.isnan(false_mean[k])]
    out = {"margin_pos1": per_position[0] if per_position else math.nan, "margin_all": _mean(per_position)}
    firsts = [_logp(r)[0] for r in kinds.get(AUTHOR_FIRST_KIND, []) if _logp(r)]
    out["margin_any_first"] = max(firsts) - false_mean[0] if firsts and not math.isnan(false_mean[0]) else math.nan
    own = lists.get(OWN_FIRST_CANDIDATE)
    out["own_margin"] = true[0] - own[0] if own else math.nan
    return out
