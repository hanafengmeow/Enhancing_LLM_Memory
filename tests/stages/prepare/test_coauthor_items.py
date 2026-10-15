"""The coauthor items (elm.stages.prepare.coauthor_items): one item per paper that can have one, the Williams
orders of the team kind, the true list first, the reasons for the papers left out. The real papers (with
--limit, against the lines of data/prepared/mc_coauthor.jsonl) are tested with the entry point,
tests/stages/prepare/test_pipeline.py."""

from elm.authorship.names import FORMAT, format_list
from elm.stages.prepare.coauthor_items import COAUTHOR_ITEM_KEYS, KIND, build_coauthor_items, print_report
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


def test_the_report_shows_the_example_as_the_question_does(capsys):
    """The example's options are printed by names.format_list: at most 8 names, then "; et al."."""
    long_ = {"paper_id": "p9", "authors": [f"A. Name{i}" for i in range(10)], "citation_bin": "0-2"}
    items, skipped = build_coauthor_items([long_, *PAPERS], {**COAUTHORS, "p9": COAUTHORS["p1"]}, seed=1)
    print_report(items, skipped, [long_, *PAPERS])
    out = capsys.readouterr().out
    assert "papers: 5 | items: 2 | without an item: 3" in out
    assert f"    true : {format_list(items[0]['options'][0])}\n" in out and format_list(items[0]["options"][0]).endswith(
        "A. Name7; et al.")
