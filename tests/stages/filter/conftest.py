"""Shared pieces of the filter tests: hand-built "team" items for the measure path, served instead of
data/prepared/mc_team.jsonl (which need not be built)."""

import pytest

from elm.authorship.names import initial_surname
from elm.stages.filter.measure import run as measure
from elm.stages.filter.results import MC_KIND_TEAM

# The four Williams orders of team_items.py: the stored option shown as A, B, C, D (0 = the true list).
ORDERS = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]]


def fake_team_items(papers: list[dict]) -> dict[str, dict]:
    """One team item per paper, as team_items.py writes them: the true list first, three made-up teams
    of the same size, the four orders."""
    items = {}
    for p in papers:
        true = [initial_surname(a) for a in p["authors"]]
        false = [[f"{chr(65 + k)}. Fake{j}" for j in range(len(true))] for k in range(3)]
        items[p["paper_id"]] = {"paper_id": p["paper_id"], "kind": MC_KIND_TEAM, "options": [true, *false],
                                "correct_index": 0, "false_sources": ["s1", "s2", "s3"], "orders": ORDERS,
                                "format": "initial_surname", "bin_window": 0, "over_cap": 0}
    return items


@pytest.fixture()
def serve_team_items(monkeypatch):
    """``serve_team_items(papers)`` builds the items of ``papers`` and serves them to the measure path
    (and its report) instead of mc_team.jsonl; returns them."""
    def serve(papers):
        items = fake_team_items(papers)
        monkeypatch.setitem(measure.KINDS, MC_KIND_TEAM, (lambda: items, measure.KINDS[MC_KIND_TEAM][1]))
        return items
    return serve
