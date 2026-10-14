"""The coauthor items (elm.stages.prepare.coauthor_items): one item per paper that can have one, the Williams
orders of the team kind, the true list first, the reasons for the papers left out; and the real papers with
--limit (skipped while data/prepared/coauthors.jsonl is not unpacked)."""

import json

import pytest

from elm.authorship.names import FORMAT
from elm.stages.prepare.coauthor_items import (COAUTHOR_ITEM_KEYS, KIND, MC_COAUTHOR_FILE, build_coauthor_items,
                                               write_coauthor_items)
from elm.stages.prepare.results import coauthors_file
from elm.stages.prepare.team_items import ORDERS


def co(name, aid):
    return {"author_id": aid, "name": name, "n_shared_papers": 1}


PAPERS = [{"paper_id": "p1", "authors": ["A. One", "B. Two", "C. Three"], "citation_bin": "0-2"},
          {"paper_id": "p2", "authors": ["D. Solo"], "citation_bin": "0-2"},
          {"paper_id": "p3", "authors": ["E. Five", "F. Six"], "citation_bin": "3-4"},
          {"paper_id": "p4", "authors": ["G. Seven", "H. Eight"], "citation_bin": "3-4"}]
COAUTHORS = {"p1": {"first_author_id": "1", "coauthors": [co("X. Ex", "a"), co("Y. Why", "b"), co("Z. Zed", "c")]},
             "p2": {"first_author_id": "2", "coauthors": [co("X. Ex", "a"), co("Y. Why", "b"), co("Z. Zed", "c")]},
             "p3": {"first_author_id": None, "coauthors": []},
             "p4": {"first_author_id": "4", "coauthors": [co("F. Six", "d"), co("X. Ex", "a")]}}


def test_items_and_the_reasons_for_the_rest():
    items, skipped = build_coauthor_items(PAPERS, COAUTHORS, seed=1)
    assert [it["paper_id"] for it in items] == ["p1"]
    assert dict(skipped) == {"single author": 1, "no co-author list": 1, "fewer than 3 co-authors who can stand in": 1}
    it = items[0]
    assert tuple(it) == COAUTHOR_ITEM_KEYS and it["kind"] == KIND == "coauthor" and it["format"] == FORMAT
    assert it["correct_index"] == 0 and it["options"][0] == ["A. One", "B. Two", "C. Three"]
    assert it["orders"] == [list(o) for o in ORDERS] and sorted(it["swapped_in"]) == ["X. Ex", "Y. Why", "Z. Zed"]


@pytest.mark.skipif(not coauthors_file().exists(), reason="data/prepared/coauthors.jsonl is not unpacked")
def test_real_papers_with_limit(tmp_dir):
    path = write_coauthor_items(limit=60, out_dir=tmp_dir)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert path.name == MC_COAUTHOR_FILE and 0 < len(rows) <= 60
    for r in rows:
        pos = r["swap_position"] - 1
        assert all(o[:pos] + o[pos + 1:] == r["options"][0][:pos] + r["options"][0][pos + 1:] for o in r["options"][1:])
