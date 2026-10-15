"""What a gap run leaves for the label stage (elm.stages.gap.results): the candidate texts and the loader."""

import json

from elm.stages.gap.results import (AUTHOR_FIRST_KIND, CANDIDATE_LOGP_FILE, LIST_KIND, WRITTEN_COLUMNS, candidate_texts,
                                    load_candidate_logp)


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


def test_the_loader_groups_the_rows_by_paper_in_file_order(tmp_dir):
    rows = [{"paper_id": "a", "kind": LIST_KIND, "candidate_index": 0}, {"paper_id": "b", "kind": LIST_KIND, "candidate_index": 0},
            {"paper_id": "a", "kind": LIST_KIND, "candidate_index": 1}, {"paper_id": "a", "kind": AUTHOR_FIRST_KIND, "candidate_index": 0}]
    (tmp_dir / CANDIDATE_LOGP_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    got = load_candidate_logp(tmp_dir)
    assert list(got) == ["a", "b"] and [r["candidate_index"] for r in got["a"]] == [0, 1, 0]
    assert load_candidate_logp(tmp_dir / "missing") == {}
    assert set(WRITTEN_COLUMNS) == {CANDIDATE_LOGP_FILE, "bin_table.csv"}               # the old path's logprobs.jsonl is gone
