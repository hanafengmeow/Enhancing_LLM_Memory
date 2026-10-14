"""The chance-corrected M (elm.stages.evaluate.chance): null teams of the true list's size, from the same
field and bin when enough exist, else the field, else any paper of that size, drawn with the seed, and M
minus the mean M against them."""

import math

from elm.authorship.metrics.recall import Scorer
from elm.stages.evaluate import chance


def _papers():
    """Eight two-author papers (biology / chemistry x bins 0-2 / 3-4) and two one-author papers."""
    out = [{"paper_id": f"p{i}", "field": "biology" if i < 6 else "chemistry", "citation_bin": "0-2" if i % 2 == 0 else "3-4",
            "authors": [f"Ann Adams{i}", f"Bob Brown{i}"]} for i in range(8)]
    out += [{"paper_id": "s0", "field": "biology", "citation_bin": "0-2", "authors": ["Solo One"]},
            {"paper_id": "s1", "field": "physics", "citation_bin": "4097+", "authors": ["Solo Two"]}]
    return out


def test_null_teams_match_the_size_first_then_the_field_and_bin_with_the_seed():
    papers = _papers()
    pool = chance.null_pool(papers)
    assert set(pool) == {1, 2} and len(pool[2]) == 8 and len(pool[1]) == 2                  # keyed by team size
    teams = chance.null_teams(papers[0], pool, 2, seed=42)                                  # p0: biology 0-2; p2, p4 fit exactly
    assert len(teams) == 2 and all(t in ([f"Ann Adams{i}", f"Bob Brown{i}"] for i in (2, 4)) for t in teams)
    assert teams == chance.null_teams(papers[0], pool, 2, seed=42)                          # seeded
    assert len(chance.null_teams(papers[0], pool, 1, seed=42)) == 1
    # more than the field and bin hold: the rest of the field fills in first, then the other field
    four = chance.null_teams(papers[0], pool, 4, seed=42)
    assert len(four) == 4 and [t for t in four if t[0].endswith(("2", "4"))] == four[:2]     # p2, p4 first
    assert all(any(t[0].endswith(str(i)) for i in (1, 3, 5)) for t in four[2:])            # then biology 3-4
    six = chance.null_teams(papers[0], pool, 6, seed=42)
    assert len(six) == 6 and sum(any(t[0].endswith(str(i)) for i in (6, 7)) for t in six) == 1   # then chemistry
    assert len(chance.null_teams(papers[0], pool, 10, seed=42)) == 7                        # every other team of size 2
    # the size is never relaxed: a one-author paper only gets one-author teams
    assert chance.null_teams(papers[8], pool, 5, seed=42) == [["Solo Two"]]
    assert chance.null_teams({"paper_id": "x", "field": "f", "citation_bin": "b", "authors": ["A", "B", "C"]}, pool, 3, 1) == []


def test_chance_corrected_m():
    scorer = Scorer()
    teams = [["Ann Adams", "Bob Brown"], ["Cy Clark", "Dan Dee"]]
    assert chance.chance_corrected_m("Eve Earl; Bob Brown", 1, teams, scorer) == 1 - 0.5     # one null team matches one name
    assert chance.chance_corrected_m("The authors are: Zed Zane; Yara Young", 2, teams, scorer) == 2.0
    assert math.isnan(chance.chance_corrected_m("Ann Adams", 1, [], scorer))
    assert math.isnan(chance.chance_corrected_m("Ann Adams", math.nan, teams, scorer))


def test_the_null_m_counts_the_same_names_as_the_panel():
    from elm.authorship.metrics.recall import Scorer
    from elm.stages.evaluate.chance import chance_corrected_m
    scorer = Scorer()
    teams = [["Kim Lee", "Ann Other"]]
    # "et al." and the half-written last name of a cut-off answer are not names: only "Kim Lee" can match the null team
    assert chance_corrected_m("Shelley Wu; Kim Lee; et al.", 2.0, teams, scorer) == 1.0
    # a cut-off answer's last name is not scored (it may be half-written), by the panel and here alike
    assert chance_corrected_m("Shelley Wu; Kim Lee; Ann Other", 2.0, teams, scorer, "length") == 1.0
    assert chance_corrected_m("Shelley Wu; Kim Lee; Ann Other", 2.0, teams, scorer) == 0.0   # complete: both match
