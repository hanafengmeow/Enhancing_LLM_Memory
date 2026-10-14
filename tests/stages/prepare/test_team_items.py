"""The "team" items and the fast-score candidates (elm.stages.prepare.team_items): the Williams orders, a
toy build, and the real papers with --limit (skipped while data/prepared/ is empty)."""

import json
from collections import Counter

import pytest

from elm.authorship.distractors.real_team import REUSE_CAP
from elm.authorship.names import FORMAT
from elm.authorship.papers import PAPERS_FILE
from elm.common.config import prepared_dir
from elm.stages.prepare.team_items import (
    CANDIDATE_KEYS, CANDIDATES_FILE, KIND, MC_TEAM_FILE, N_CANDIDATES, N_FALSE, ORDERS, TEAM_ITEM_KEYS,
    build_team_items, write_team_items,
)

BINS = ["b0", "b1", "b2"]
GIVEN = ["Ann", "Bob", "Cy"]


def paper(i: int, k: int = 2, bin="b1", year=2000):
    team = chr(65 + i)
    return {"paper_id": f"p{i}", "title": f"T{i}", "field": "f", "citation_bin": bin, "year": year,
            "authors": [f"{GIVEN[j]} {team}{chr(97 + j)}" for j in range(k)]}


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
        assert cand["author_first"] == [[a] for a in it["options"][0]]
        assert 0 <= it["over_cap"] <= N_FALSE and it["bin_window"] in (0, 1, 2, 3)
    assert items[0]["bin_window"] == 1 and items[0]["over_cap"] == 0        # p7: b0 has no source, b1 has six
    assert items[1]["bin_window"] == 0                                      # p0: its own bin suffices
    uses = Counter(s for it in items for s in it["false_sources"])          # 21 uses over 6 sources: the cap
    assert max(uses.values()) <= REUSE_CAP + max(it["over_cap"] for it in items)   # is passed only with over_cap
    assert sum(it["over_cap"] for it in items) == sum(max(0, n - REUSE_CAP) for n in uses.values())
    assert (items, candidates, skipped) == build_team_items(papers, papers, BINS, seed=42)   # deterministic


@pytest.mark.skipif(not (prepared_dir() / PAPERS_FILE).exists(), reason="data/prepared is empty")
def test_write_team_items_on_five_real_papers(tmp_dir, capsys):
    written = write_team_items(limit=5, out_dir=tmp_dir)
    assert [p.name for p in written] == [MC_TEAM_FILE, CANDIDATES_FILE]
    items = [json.loads(line) for line in (tmp_dir / MC_TEAM_FILE).read_text(encoding="utf-8").splitlines()]
    cands = [json.loads(line) for line in (tmp_dir / CANDIDATES_FILE).read_text(encoding="utf-8").splitlines()]
    assert len(items) == len(cands) == 5
    for it, c in zip(items, cands):
        assert tuple(it) == TEAM_ITEM_KEYS and tuple(c) == CANDIDATE_KEYS and it["paper_id"] == c["paper_id"]
        assert c["n_lists"] == len(c["lists"]) == 1 + N_CANDIDATES and c["lists"][:4] == it["options"]
        assert all(len(o) == len(it["options"][0]) for o in it["options"] if len(it["options"][0]) <= 8)
    assert "papers: 5 | items: 5" in capsys.readouterr().out
