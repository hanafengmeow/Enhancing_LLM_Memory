"""The fast-score margins of one paper from a gap run's candidate rows (plan_v3.md section 5): how much likelier
the true names are than the names of the real teams of other papers, position by position. The formula is
authorship/metrics/margins.margins (one owner, shared with the steer score); this module only reads the rows:
the scored positions of each list (``names.scored_names``: the first LIST_CAP, never "et al.", the rule the gap
stage records), the false teams (every list after the true one, in index order) and the own first name."""

from __future__ import annotations

import math

from ...authorship.metrics.margins import margins
from ...authorship.names import scored_names
from ..gap.results import AUTHOR_FIRST_KIND, LIST_KIND, OWN_FIRST_CANDIDATE, TRUE_CANDIDATE
from .results import MARGIN_COLUMNS

NO_MARGINS = {k: math.nan for k in MARGIN_COLUMNS}   # a label run without a gap run


def _logp(row: dict) -> list[float]:
    """The per-name log p of the scored positions of a candidate row."""
    return [float(x) for x in scored_names(row.get("per_name_logp") or [])]


def paper_margins(rows: list[dict]) -> dict:
    """MARGIN_COLUMNS of one paper: the margins of ``margins`` from its rows (kind ``list``: index 0 the true
    list, 1-19 the false teams, -1 the model's own first name; kind ``author_first``: each true author alone as
    the first name; a row without a kind is a list), every margin NaN when the true list or every false team is
    missing; and ``n_false_lists``, the false teams with at least one scored name that the margins average over
    (fewer than 19 for the papers whose pool was short; 0 when the gap run has no row of the paper)."""
    lists, firsts = {}, []
    for r in rows:
        kind = r.get("kind") or LIST_KIND
        if kind == LIST_KIND:
            lists[int(r["candidate_index"])] = _logp(r)
        elif kind == AUTHOR_FIRST_KIND and _logp(r):
            firsts.append(_logp(r)[0])
    false = [lists[i] for i in sorted(lists) if i > TRUE_CANDIDATE and lists[i]]
    own = lists.get(OWN_FIRST_CANDIDATE)
    return {**margins(lists.get(TRUE_CANDIDATE) or [], false, firsts, own[0] if own else None),
            "n_false_lists": len(false)}
