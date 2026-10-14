"""Shared pieces of the filter tests: hand-built "team" items (and their second draw, kind team_b) for the
measure path, served instead of data/prepared/mc_team.jsonl and mc_team_b.jsonl (which need not be built);
and the letter-mass threshold set to 0 for every test (the tiny random model spreads its next token over
the whole vocabulary, a letter mass of about 1e-5, so the early check would stop every run; the tests of
that check set their own threshold)."""

import pytest

from elm.authorship.names import initial_surname
from elm.stages.filter.measure import run as measure
from elm.stages.filter.results import MC_KIND_TEAM, MC_KIND_TEAM_B

# The four Williams orders of team_items.py: the stored option shown as A, B, C, D (0 = the true list).
ORDERS = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]]


def fake_team_items(papers: list[dict], kind: str = MC_KIND_TEAM) -> dict[str, dict]:
    """One item of ``kind`` per paper, as team_items.py writes them: the true list first, three made-up
    teams of the same size (other teams and sources for team_b, plus ``first_draw_sources``), the four orders."""
    items = {}
    tag, sources = ("Fake", ["s1", "s2", "s3"]) if kind == MC_KIND_TEAM else ("Other", ["t1", "t2", "t3"])
    for p in papers:
        true = [initial_surname(a) for a in p["authors"]]
        false = [[f"{chr(65 + k)}. {tag}{j}" for j in range(len(true))] for k in range(3)]
        items[p["paper_id"]] = {"paper_id": p["paper_id"], "kind": kind, "options": [true, *false],
                                "correct_index": 0, "false_sources": sources, "orders": ORDERS,
                                "format": "initial_surname", "bin_window": 0, "over_cap": 0, "et_al_mismatch": 0}
        if kind == MC_KIND_TEAM_B:
            items[p["paper_id"]]["first_draw_sources"] = ["s1", "s2", "s3"]
    return items


@pytest.fixture()
def serve_team_items(monkeypatch):
    """``serve_team_items(papers, papers_b=None)`` builds the team items of ``papers`` (and the team_b
    items of ``papers_b``, a subset, when given) and serves them to the measure path (and its report)
    instead of mc_team.jsonl / mc_team_b.jsonl; returns the team items."""
    def serve(papers, papers_b=None):
        items = fake_team_items(papers)
        monkeypatch.setitem(measure.KINDS, MC_KIND_TEAM, (lambda: items, measure.KINDS[MC_KIND_TEAM][1]))
        if papers_b is not None:
            items_b = fake_team_items(papers_b, MC_KIND_TEAM_B)
            monkeypatch.setitem(measure.KINDS, MC_KIND_TEAM_B, (lambda: items_b, measure.KINDS[MC_KIND_TEAM_B][1]))
        return items
    return serve


@pytest.fixture(autouse=True)
def tiny_model_letter_mass(monkeypatch):
    """label.letter_mass_min as 0 for the measure path (see the module docstring)."""
    monkeypatch.setattr(measure, "letter_mass_floor", lambda: 0.0)
