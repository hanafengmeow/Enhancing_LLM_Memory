"""Where the false lists of the build texts come from (elm.stages.vectors.negatives): the draw from a pool
of build papers only, the dev-pool fallback when it runs dry, the team items' lists, the items the methods
read, the counts, and the leakage share."""

import math

import pytest

from elm.authorship.names import author_keys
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
        mine = author_keys(by[r["paper_id"]]["authors"])
        assert not any(mine & author_keys(lst) for lst in r["lists"])                  # no shared author key
        assert len({tuple(lst) for lst in r["lists"]}) == 3 and r["bin_window"] in (0, 1, 2, 3)
        assert isinstance(r["over_cap"], int) and r["et_al_mismatch"] == 0
    assert records == negatives.draw_from_build_pool(build, build, bins, seed=42)   # deterministic
    wider = negatives.draw_from_build_pool(build, pool_papers, bins, seed=42)         # the tune papers in the pool: they may be drawn
    assert all(set(r["sources"]) <= {p["paper_id"] for p in pool_papers} for r in wider)


def test_dev_pool_fills_the_lists_a_small_build_pool_cannot(pool_papers, bins):
    """Three build papers drawn from themselves give 2 lists each; with the dev papers (them plus two tune
    papers) the third list is a tune paper's team, the build draw unchanged, and the record says so."""
    build, dev = pool_papers[:3], pool_papers[:5]
    build_ids, dev_only = {p["paper_id"] for p in build}, {p["paper_id"] for p in pool_papers[3:5]}
    records = negatives.draw_from_build_pool(build, build, bins, seed=42, dev_papers=dev)
    short = negatives.draw_from_build_pool(build, build, bins, seed=42)
    assert [r["paper_id"] for r in records] == [r["paper_id"] for r in short] == [p["paper_id"] for p in build]
    for r, s in zip(records, short):
        assert tuple(r) == BUILD_LIST_KEYS and len(r["lists"]) == 3 and r["pool_fallback"] == "dev"
        assert set(r["sources"][:2]) <= build_ids - {r["paper_id"]} and r["sources"][2] in dev_only   # build first, then dev
        assert r["paper_id"] not in r["sources"] and len({tuple(lst) for lst in r["lists"]}) == 3
        assert r["bin_window"] in (0, 1, 2, 3) and isinstance(r["over_cap"], int) and isinstance(r["et_al_mismatch"], int)
        assert len(s["lists"]) == 2 and s["pool_fallback"] is None and s["lists"] == r["lists"][:2]   # the build draw unchanged
    assert records == negatives.draw_from_build_pool(build, build, bins, seed=42, dev_papers=dev)     # deterministic
    assert negatives.build_records("build_pool", build, build, {}, bins, 42, dev_papers=dev) == records
    assert negatives.build_records("build_pool", build, build, {}, bins, 42) == short
    assert negatives.lists_per_paper(records) == {"0": 0, "1": 0, "2": 0, "3": 3} and negatives.n_from_dev_pool(records) == 3
    assert negatives.lists_per_paper(short) == {"0": 0, "1": 0, "2": 3, "3": 0} and negatives.n_from_dev_pool(short) == 0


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
    # DUP-C2: the held-out paper stores "Sanghyun (Hugh) Kim", shown "S. Kim" as in the build text: it leaks
    # (its stored text keys hugh_s, which the text keys never held)
    shown_kim = {"a": {"options": [["S. Kim", "J. Park"], ["A. One", "B. Two"]], "correct_index": 0}}
    assert negatives.leakage_share(shown_kim, [{"authors": ["Sanghyun (Hugh) Kim"]}]) == 1.0
    assert negatives.leakage_share(shown_kim, [{"authors": ["S. Hugh"]}]) == 0.0


def test_the_build_draw_ignores_the_order_of_the_build_papers():
    from elm.stages.vectors.negatives import draw_from_build_pool
    papers = [{"paper_id": f"p{i}", "title": f"T{i}", "field": "f", "citation_bin": ("b0", "b1")[i % 2], "year": 2000 + i % 3,
               "authors": [f"A{i} One", f"B{i} Two"]} for i in range(12)]
    first = draw_from_build_pool(papers, papers, ["b0", "b1"], seed=3)
    second = draw_from_build_pool(list(reversed(papers)), papers, ["b0", "b1"], seed=3)
    assert [r["paper_id"] for r in first] == [p["paper_id"] for p in papers]           # records in the input order
    assert {r["paper_id"]: r["sources"] for r in first} == {r["paper_id"]: r["sources"] for r in second}


def test_bin_distances_of_the_false_lists(bins):
    """run.json ``false_list_bin_distance`` (plan v3 6.1, audit STE-F7): the worked example of negatives.py -- a
    paper in 33-64 whose lists come from papers in 33-64, 65-128 and 9-16 lies 0, 1 and 2 bins from them; a paper
    whose bin is unknown gives None and is counted apart."""
    papers = [{"paper_id": "me", "citation_bin": "33-64"}, {"paper_id": "same", "citation_bin": "33-64"},
              {"paper_id": "up", "citation_bin": "65-128"}, {"paper_id": "down", "citation_bin": "9-16"},
              {"paper_id": "odd", "citation_bin": None}]
    records = [{"paper_id": "me", "sources": ["same", "up", "down"]}, {"paper_id": "odd", "sources": ["up"]},
               {"paper_id": "none", "sources": []}]
    d = negatives.bin_distances(records, papers, bins)
    assert d == {"me": [0, 1, 2], "odd": [None], "none": []}
    s = negatives.bin_distance_summary(d)
    assert s == {"per_paper": d, "counts": {"0": 1, "1": 1, "2": 1}, "mean": 1.0, "max": 2, "n_unknown": 1}
    assert negatives.bin_distance_summary({}) == {"per_paper": {}, "counts": {}, "mean": None, "max": None, "n_unknown": 0}
