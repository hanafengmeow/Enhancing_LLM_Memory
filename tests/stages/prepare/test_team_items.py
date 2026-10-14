"""The "team" items, their second draw (kind team_b) and the fast-score candidates
(elm.stages.prepare.team_items): the Williams orders, a toy build, the stratified seeded sample, the second
draw's lists never equal to the first draw's, and the real papers with --limit (skipped while
data/prepared/ is empty)."""

import json
from collections import Counter

import pytest

from elm.authorship.distractors.real_team import REUSE_CAP
from elm.authorship.names import FORMAT
from elm.authorship.papers import PAPERS_FILE
from elm.common.config import load_config, prepared_dir
from elm.stages.prepare.team_items import (
    CANDIDATE_KEYS, CANDIDATES_FILE, KIND, KIND_B, MC_TEAM_B_FILE, MC_TEAM_FILE, N_CANDIDATES, N_FALSE, ORDERS,
    TEAM_B_ITEM_KEYS, TEAM_ITEM_KEYS, build_team_b_items, build_team_items, second_draw_sample, write_team_items,
)

BINS = ["b0", "b1", "b2"]
GIVEN = ["Ann", "Bob", "Cy"]


def paper(i: int, k: int = 2, bin="b1", year=2000):
    team = chr(65 + i)
    return {"paper_id": f"p{i}", "title": f"T{i}", "field": "f", "citation_bin": bin, "year": year,
            "authors": [f"{GIVEN[j % len(GIVEN)]} {team}{chr(97 + j)}" for j in range(k)]}


def test_orders_are_a_williams_square():
    assert len(ORDERS) == 4 and all(sorted(o) == [0, 1, 2, 3] for o in ORDERS)
    for position in range(4):                                              # each option once in each position
        assert sorted(o[position] for o in ORDERS) == [0, 1, 2, 3]
    pairs = [(o[i], o[i + 1]) for o in ORDERS for i in range(3)]           # each option directly after each other once
    assert len(set(pairs)) == 12 and all(a != b for a, b in pairs)
    assert ORDERS == ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))   # ABDC, BCAD, CDBA, DACB


def test_toy_build():
    # p7 (bin b0) first: its sources are the six 2-author papers of b1; p6 is the only 3-author paper.
    papers = [paper(7, bin="b0", year=2003), *[paper(i, year=2000 + i) for i in range(6)], paper(6, k=3)]
    items, candidates, skipped = build_team_items(papers, papers, BINS, seed=42)
    assert [it["paper_id"] for it in items] == [p["paper_id"] for p in papers[:7]]
    assert skipped == ["p6"]                                                # no other 3-author paper: no source
    for it, cand, p in zip(items, candidates, papers[:7]):
        team = chr(65 + int(p["paper_id"][1:]))
        assert tuple(it) == TEAM_ITEM_KEYS and tuple(cand) == CANDIDATE_KEYS
        assert it["kind"] == KIND and it["format"] == cand["format"] == FORMAT
        assert it["correct_index"] == 0 and it["orders"] == [list(o) for o in ORDERS]
        assert it["options"][0] == [f"{g[0]}. {team}{chr(97 + j)}" for j, g in enumerate(GIVEN[:2])]
        assert len(it["options"]) == 1 + N_FALSE and len(it["false_sources"]) == N_FALSE
        assert p["paper_id"] not in it["false_sources"] and len(set(it["false_sources"])) == N_FALSE
        assert cand["lists"][0] == it["options"][0] and cand["lists"][1:4] == it["options"][1:]
        assert cand["sources"][0] == p["paper_id"] and cand["sources"][1:4] == it["false_sources"]
        assert len(set(cand["sources"])) == len(cand["sources"]) == cand["n_lists"] == 7   # 6 other 2-author papers
        assert cand["author_first"] == [[a] for a in it["options"][0]]                 # 2 authors: both
        assert 0 <= it["over_cap"] <= N_FALSE and it["bin_window"] in (0, 1, 2, 3)
        assert it["et_al_mismatch"] == cand["et_al_mismatch"] == 0                      # no list is over the cap
    assert items[0]["bin_window"] >= 1                                      # p7: b0 has no source but p7
    uses = Counter(s for it in items for s in it["false_sources"])          # 21 uses over 6 sources: the cap
    assert max(uses.values()) <= REUSE_CAP + max(it["over_cap"] for it in items)   # is passed only with over_cap
    assert sum(it["over_cap"] for it in items) == sum(max(0, n - REUSE_CAP) for n in uses.values())
    assert (items, candidates, skipped) == build_team_items(papers, papers, BINS, seed=42)   # deterministic


def test_the_draw_order_is_shuffled_so_no_bin_is_served_last():
    # 2-author papers, sorted by bin like papers_9108.csv: 12 in b0, 12 in b1, 3 in b2 (the "top bin").
    # Drawn in file order, b0 and b1 would use up b1 before b2 draws; the seeded shuffle makes the result
    # independent of the order of ``chosen``, and the output keeps that order.
    papers = [paper(i, bin=["b0", "b1", "b2"][0 if i < 12 else 1 if i < 24 else 2], year=2000 + i % 5) for i in range(27)]
    items, candidates, skipped = build_team_items(papers, papers, BINS, seed=42)
    assert [it["paper_id"] for it in items] == [c["paper_id"] for c in candidates] == [p["paper_id"] for p in papers]
    again, _, _ = build_team_items(papers, list(reversed(papers)), BINS, seed=42)
    assert {it["paper_id"]: it for it in again} == {it["paper_id"]: it for it in items}
    assert [it["paper_id"] for it in again] == [p["paper_id"] for p in reversed(papers)]
    assert build_team_items(papers, papers, BINS, seed=43)[0] != items            # the order is seeded


def test_author_first_is_capped_at_the_scored_names():
    papers = [paper(i, k=12, year=2000 + i) for i in range(4)]                   # 12 authors each
    _, candidates, _ = build_team_items(papers, papers, BINS, seed=42)
    for c in candidates:
        assert c["author_first"] == [[a] for a in c["lists"][0][:8]] and len(c["lists"][0]) == 12


def test_candidate_lists_are_distinct_as_lists_of_names():
    # p1 and p9 carry the same team (twins); p2 and p8 too. Each team may appear once among the 20
    # lists, whichever paper carries it, and the extras skip the question's lists by name.
    papers = [paper(i, year=2000 + i) for i in range(8)]
    twins = [{**paper(1, year=2010), "paper_id": "p9"}, {**paper(2, year=2011), "paper_id": "p8"}]
    papers = papers[:8] + twins
    items, candidates, skipped = build_team_items(papers, papers, BINS, seed=42)
    assert skipped == []
    for it, cand in zip(items, candidates):
        lists = [tuple(lst) for lst in cand["lists"]]
        assert len(set(lists)) == len(lists) == cand["n_lists"]
        assert len(set(cand["sources"])) == len(cand["sources"])
        assert cand["n_lists"] <= 1 + 7                       # 8 distinct teams other than the paper's own
    me = candidates[0]
    assert me["n_lists"] == 8 and sorted(len(lst) for lst in me["lists"]) == [2] * 8


def test_a_long_true_list_gets_long_false_lists_and_records_a_mismatch():
    long_ = [paper(i, k=12, year=2000 + i) for i in range(2)]               # two 12-author papers: one source each
    eight = [paper(i, k=8, year=2000 + i) for i in range(2, 6)]             # four 8-author papers
    items, candidates, skipped = build_team_items(long_ + eight, long_ + eight, BINS, seed=42)
    assert skipped == []
    by_id = {it["paper_id"]: it for it in items}
    assert by_id["p0"]["false_sources"][0] == "p1" and by_id["p0"]["et_al_mismatch"] == 2
    assert [len(o) for o in by_id["p0"]["options"]] == [12, 12, 8, 8]
    assert by_id["p2"]["et_al_mismatch"] == 0 and all(len(o) == 8 for o in by_id["p2"]["options"])
    c = {c["paper_id"]: c for c in candidates}
    assert c["p0"]["et_al_mismatch"] == 2 + 2 and c["p0"]["n_lists"] == 6         # every other paper, once
    assert c["p2"]["et_al_mismatch"] == 2 and c["p2"]["n_lists"] == 6


def test_second_draw_sample_is_stratified_and_seeded():
    # 30 papers: 12 in b0, 12 in b1, 6 in b2; 20 asked -> 7, 7, 6 (b2 has only 6), bin order, file order inside
    papers = [paper(i, bin=["b0", "b1", "b2"][min(i // 12, 2)]) for i in range(30)]
    sample = second_draw_sample(papers, BINS, 20, seed=42)
    assert Counter(p["citation_bin"] for p in sample) == {"b0": 7, "b1": 7, "b2": 6}
    ids = [p["paper_id"] for p in sample]
    assert ids == [p["paper_id"] for p in papers if p["paper_id"] in set(ids)]        # bin order, file order inside
    assert sample == second_draw_sample(papers, BINS, 20, seed=42)                      # seeded
    assert sample != second_draw_sample(papers, BINS, 20, seed=43)                      # the seed matters
    assert [p["paper_id"] for p in second_draw_sample(papers, BINS, 100, seed=1)] == [p["paper_id"] for p in papers]
    assert second_draw_sample([], BINS, 20, seed=42) == []


def test_second_draw_lists_never_equal_the_first_draw_lists():
    # 2-author papers of b1 (years 2000-2009) plus twins carrying the teams of p1 and p2: the second draw
    # must skip the first draw's sources AND their lists, even on another paper (the twin)
    papers = [paper(i, year=2000 + i) for i in range(10)]
    papers += [{**paper(1, year=2011), "paper_id": "p91"}, {**paper(2, year=2012), "paper_id": "p92"}]
    items, _, skipped = build_team_items(papers, papers, BINS, seed=42)
    assert skipped == []
    first = {it["paper_id"]: it for it in items}
    sample = second_draw_sample(papers, BINS, 6, seed=42)
    items_b, skipped_b = build_team_b_items(papers, sample, first, BINS, seed=42)
    assert skipped_b == [] and [it["paper_id"] for it in items_b] == [p["paper_id"] for p in sample]
    for it in items_b:
        a = first[it["paper_id"]]
        assert tuple(it) == TEAM_B_ITEM_KEYS and it["kind"] == KIND_B and a["kind"] == KIND
        assert it["options"][0] == a["options"][0] and it["correct_index"] == 0 and it["orders"] == a["orders"]
        assert it["first_draw_sources"] == a["false_sources"] and it["format"] == FORMAT
        assert not set(it["false_sources"]) & set(a["false_sources"])                  # other source papers
        assert not {tuple(o) for o in it["options"][1:]} & {tuple(o) for o in a["options"]}   # other lists by name
        assert len({tuple(o) for o in it["options"]}) == 1 + N_FALSE and it["paper_id"] not in it["false_sources"]
    assert (items_b, skipped_b) == build_team_b_items(papers, sample, first, BINS, seed=42)   # deterministic
    # the second draw continues the first draw's final counter: 12 papers x 3 lists over 12 sources use
    # nearly every source 3 times, so second-draw lists go over the cap (a fresh counter would give none),
    # and the overruns of both draws together are exactly the uses beyond 3 of the combined counter
    both = Counter(s for it in [*items, *items_b] for s in it["false_sources"])
    assert sum(it["over_cap"] for it in items_b) > 0
    assert sum(it["over_cap"] for it in [*items, *items_b]) == sum(max(0, n - REUSE_CAP) for n in both.values())
    # with a source left free by the first draw, the second draw takes it before any used-up one
    spare = {**paper(20, year=1990), "paper_id": "p20"}                            # never chosen: far year
    items_b, _ = build_team_b_items([*papers, spare], sample[:1], first, BINS, seed=42)
    assert "p20" in items_b[0]["false_sources"] and items_b[0]["over_cap"] == N_FALSE - 1
    # a paper whose field has only three other teams has nothing left for a second draw: skipped, no item
    few = [paper(i, year=2000 + i) for i in range(4)]
    items, _, _ = build_team_items(few, few, BINS, seed=42)
    items_b, skipped_b = build_team_b_items(few, few, {it["paper_id"]: it for it in items}, BINS, seed=42)
    assert items_b == [] and skipped_b == [p["paper_id"] for p in few]


@pytest.mark.skipif(not (prepared_dir() / PAPERS_FILE).exists(), reason="data/prepared is empty")
def test_write_team_items_on_five_real_papers(tmp_dir, capsys):
    written = write_team_items(limit=5, out_dir=tmp_dir)
    assert [p.name for p in written] == [MC_TEAM_FILE, CANDIDATES_FILE, MC_TEAM_B_FILE]
    items = [json.loads(line) for line in (tmp_dir / MC_TEAM_FILE).read_text(encoding="utf-8").splitlines()]
    cands = [json.loads(line) for line in (tmp_dir / CANDIDATES_FILE).read_text(encoding="utf-8").splitlines()]
    assert len(items) == len(cands) == 5
    for it, c in zip(items, cands):
        assert tuple(it) == TEAM_ITEM_KEYS and tuple(c) == CANDIDATE_KEYS and it["paper_id"] == c["paper_id"]
        assert c["n_lists"] == len(c["lists"]) == 1 + N_CANDIDATES and c["lists"][:4] == it["options"]
        assert all(len(o) == len(it["options"][0]) for o in it["options"] if len(it["options"][0]) <= 8)
        assert all((len(o) > 8) == (len(it["options"][0]) > 8) for o in it["options"]) or it["et_al_mismatch"]
        assert len({tuple(lst) for lst in c["lists"]}) == c["n_lists"]
    # the second draw: all five are sampled (fewer than n_papers), with new sources and lists
    second = load_config()["prepare"]["second_draw"]
    assert second["n_papers"] == 500 and second["seed"] == 42
    items_b = [json.loads(line) for line in (tmp_dir / MC_TEAM_B_FILE).read_text(encoding="utf-8").splitlines()]
    first = {it["paper_id"]: it for it in items}
    assert [it["paper_id"] for it in items_b] == [it["paper_id"] for it in items]
    for it in items_b:
        a = first[it["paper_id"]]
        assert tuple(it) == TEAM_B_ITEM_KEYS and it["kind"] == KIND_B and it["first_draw_sources"] == a["false_sources"]
        assert not set(it["false_sources"]) & set(a["false_sources"])
        assert not {tuple(o) for o in it["options"][1:]} & {tuple(o) for o in a["options"]}
    out = capsys.readouterr().out
    assert "papers: 5 | items: 5" in out and "second draw (kind team_b; n_papers 500, seed 42): sample 5 papers" in out
