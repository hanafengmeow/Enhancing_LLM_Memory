"""Where the false lists of the build texts come from (elm.stages.vectors.negatives): the draw from a pool
of build papers only, the team items' lists, the items the methods read, and the leakage share."""

import math

import pytest

from elm.authorship.names import author_key
from elm.common.config import load_config
from elm.stages.vectors import negatives
from elm.stages.vectors.results import BUILD_LIST_KEYS

from .conftest import POOL_N_BUILD


@pytest.fixture(scope="session")
def bins():
    return load_config()["prepare"]["bins"]


def test_draw_from_build_pool_uses_only_build_papers(pool_papers, bins):
    build = pool_papers[:POOL_N_BUILD]
    by = {p["paper_id"]: p for p in build}
    records = negatives.draw_from_build_pool(build, build, bins, seed=42)
    assert [r["paper_id"] for r in records] == [p["paper_id"] for p in build]
    for r in records:
        assert tuple(r) == BUILD_LIST_KEYS and len(r["lists"]) == negatives.N_FALSE == 3
        assert set(r["sources"]) <= set(by) - {r["paper_id"]}                          # build papers only, never itself
        assert r["lists"] == [negatives.true_list(by[s]) for s in r["sources"]]        # the lists are those papers' teams
        mine = {author_key(a) for a in by[r["paper_id"]]["authors"]}
        assert not any(mine & {author_key(n) for n in lst} for lst in r["lists"])     # no shared author key
        assert len({tuple(lst) for lst in r["lists"]}) == 3 and r["bin_window"] in (0, 1, 2, 3)
        assert isinstance(r["over_cap"], int) and r["et_al_mismatch"] == 0
    assert records == negatives.draw_from_build_pool(build, build, bins, seed=42)   # deterministic
    wider = negatives.draw_from_build_pool(build, pool_papers, bins, seed=42)         # the tune papers in the pool: they may be drawn
    assert all(set(r["sources"]) <= {p["paper_id"] for p in pool_papers} for r in wider)


def test_a_pool_without_fitting_sources_gives_no_lists(five_papers, bins):
    build = five_papers[:1]                                                          # the only paper in the pool: no source
    [r] = negatives.draw_from_build_pool(build, build, bins, seed=42)
    assert r["lists"] == [] and r["sources"] == [] and r["bin_window"] is None
    assert negatives.items_from_records([r], build) == {}                            # left out: the methods skip it


def test_from_measure_items_and_the_items_the_methods_read(five_papers, team_items):
    items = team_items[0]
    build = five_papers[:3] + [{**five_papers[0], "paper_id": "no-item"}]
    records = negatives.from_measure_items(build, items)
    assert [r["paper_id"] for r in records] == [p["paper_id"] for p in five_papers[:3]]
    for r, p in zip(records, five_papers[:3]):
        it = items[p["paper_id"]]
        assert r["lists"] == it["options"][1:] and r["sources"] == it["false_sources"] and r["bin_window"] == it["bin_window"]
    built = negatives.items_from_records(records, build)
    assert list(built) == [p["paper_id"] for p in five_papers[:3]]
    it = built[five_papers[0]["paper_id"]]
    assert it["options"] == items[five_papers[0]["paper_id"]]["options"] and it["correct_index"] == 0
    assert negatives.build_records("measure_items", build, [], items, [], 42) == records
    with pytest.raises(ValueError, match="negatives"):
        negatives.build_records("nope", build, [], items, [], 42)


def test_leakage_share_counts_papers_whose_key_is_in_any_build_text():
    items = {"a": {"options": [["S. Wu", "J. Park"], ["A. One", "B. Two"], ["C. Three", "D. Four"]], "correct_index": 0}}
    assert negatives.text_keys(items) == {"wu_s", "park_j", "one_a", "two_b", "three_c", "four_d"}
    papers = [{"authors": ["Shelley Wu", "Xin Yu"]},        # the true list: leaks
              {"authors": ["Bob Two"]},                     # a false list: leaks
              {"authors": ["Nobody Else", "Jane Wu"]}]      # "wu_j" is another key: no leak
    assert negatives.leakage_share(items, papers) == pytest.approx(2 / 3)
    assert math.isnan(negatives.leakage_share(items, []))
    assert negatives.leakage_share({}, papers) == 0.0
