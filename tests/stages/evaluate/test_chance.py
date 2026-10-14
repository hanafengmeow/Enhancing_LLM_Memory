"""The chance-corrected M (elm.stages.evaluate.chance): null teams from the same field and bin, drawn with
the seed, and M minus the mean M against them."""

import math

from elm.authorship.metrics.recall import Scorer
from elm.stages.evaluate import chance


def _papers():
    return [{"paper_id": f"p{i}", "field": "biology" if i < 6 else "chemistry", "citation_bin": "0-2" if i % 2 == 0 else "3-4",
             "authors": [f"Ann Adams{i}", f"Bob Brown{i}"]} for i in range(8)]


def test_null_teams_come_from_the_same_field_and_bin_with_the_seed():
    papers = _papers()
    pool = chance.null_pool(papers)
    assert set(pool) == {("biology", "0-2"), ("biology", "3-4"), ("chemistry", "0-2"), ("chemistry", "3-4")}
    teams = chance.null_teams(papers[0], pool, 10, seed=42)
    assert len(teams) == 2 and all(t in ([f"Ann Adams{i}", f"Bob Brown{i}"] for i in (2, 4)) for t in teams)   # p2, p4; never p0
    two = chance.null_teams(papers[0], pool, 1, seed=42)
    assert len(two) == 1 and two == chance.null_teams(papers[0], pool, 1, seed=42)
    assert chance.null_teams(papers[6], pool, 5, seed=42) == []                                 # alone in chemistry 0-2
    assert chance.null_teams({"paper_id": "x", "field": "f", "citation_bin": "b"}, pool, 3, 1) == []


def test_chance_corrected_m():
    scorer = Scorer()
    teams = [["Ann Adams", "Bob Brown"], ["Cy Clark", "Dan Dee"]]
    assert chance.chance_corrected_m("Eve Earl; Bob Brown", 1, teams, scorer) == 1 - 0.5     # one null team matches one name
    assert chance.chance_corrected_m("The authors are: Zed Zane; Yara Young", 2, teams, scorer) == 2.0
    assert math.isnan(chance.chance_corrected_m("Ann Adams", 1, [], scorer))
    assert math.isnan(chance.chance_corrected_m("Ann Adams", math.nan, teams, scorer))
