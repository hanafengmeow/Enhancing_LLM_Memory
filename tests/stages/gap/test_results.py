"""What a gap run leaves for the vectors stage: the margins (elm.stages.gap.results)."""

import json

from elm.stages.gap.results import AUTHOR_FIRST_KIND, LIST_KIND, RESULTS_FILE, candidate_texts, load_margins


def test_load_margins_skips_papers_without_one(tmp_dir):
    rows = [{"paper_id": "a", "margin": -1.5}, {"paper_id": "b", "margin": None}, {"paper_id": "c", "margin": 0}]
    (tmp_dir / RESULTS_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert load_margins(tmp_dir) == {"a": -1.5, "c": 0.0}
    assert load_margins(tmp_dir / "missing") == {}


def test_texts_of_one_paper():
    row = {"lists": [["A. One", "B. Two"], ["C. Three", "D. Four"]], "author_first": [["A. One"], ["B. Two"]]}
    assert candidate_texts(row, "X. Own") == [
        (LIST_KIND, 0, "A. One; B. Two", 2), (LIST_KIND, 1, "C. Three; D. Four", 2), (LIST_KIND, -1, "X. Own;", 1),
        (AUTHOR_FIRST_KIND, 0, "A. One;", 1), (AUTHOR_FIRST_KIND, 1, "B. Two;", 1)]
    assert candidate_texts({"lists": [["A. One"]], "author_first": [["A. One"]]}, None) == [
        (LIST_KIND, 0, "A. One", 1), (AUTHOR_FIRST_KIND, 0, "A. One", 1)]           # a one-author paper: no ";"
    long = {"lists": [[f"N{i}" for i in range(9)]]}
    assert candidate_texts(long, None) == [(LIST_KIND, 0, "; ".join(f"N{i}" for i in range(8)) + "; et al.", 8)]
    own = candidate_texts(row, "The authors of this paper are not known to me")[2]
    assert own == (LIST_KIND, -1, "The authors of this paper are;", 1)                 # the own name is capped at 6 words
