"""Reading and selecting the pairs: the two versions' columns, the groups, the left-out pairs counted by reason, and the
refusals (a missing column, a paper twice, an unknown group or version, nothing left)."""

import pytest
from shared_core.common.runs import RunConfigError

from bipo.train.pairs import EMPTY_SIDE, SAME_TEXT, read_pairs, select_pairs


def test_versions_pick_their_columns_and_groups_filter(pair_row):
    rows = [pair_row(0), pair_row(1, group="notsure")]
    got, skipped = select_pairs(rows, ["known"], "verbatim")
    assert [(p["paper_id"], p["y_pos"], p["y_neg"]) for p in got] == [("p0", "Ann Lee0; B. Park", "Carl Diaz0; Dora Evans")]
    got, _ = select_pairs(rows, ["known", "notsure"], "rewritten")
    assert [p["y_neg"] for p in got] == ["C. Diaz0; D. Evans", "C. Diaz1; D. Evans"]
    assert skipped == {SAME_TEXT: 0, EMPTY_SIDE: 0}


def test_left_out_pairs_are_counted_by_reason(pair_row):
    rows = [pair_row(0), pair_row(1, y_minus_rewritten=""), pair_row(2, y_minus_rewritten="A. Lee2; B. Park")]
    got, skipped = select_pairs(rows, ["known"], "rewritten")
    assert [p["paper_id"] for p in got] == ["p0"]
    assert skipped == {SAME_TEXT: 1, EMPTY_SIDE: 1}
    got, skipped = select_pairs(rows, ["known"], "verbatim")           # the verbatim sides of the same rows differ
    assert len(got) == 3 and skipped == {SAME_TEXT: 0, EMPTY_SIDE: 0}


@pytest.mark.parametrize("groups, version", [(["knwon"], "verbatim"), (["known"], "exact")])
def test_unknown_group_or_version_is_refused(groups, version, pair_row):
    with pytest.raises(RunConfigError):
        select_pairs([pair_row(0)], groups, version)


def test_nothing_left_is_refused(pair_row):
    with pytest.raises(RunConfigError, match="no pair"):
        select_pairs([pair_row(0, y_minus="Ann Lee0; B. Park")], ["known"], "verbatim")


def test_read_refuses_a_missing_column_a_duplicate_and_an_empty_file(tmp_path, pair_row, write_pairs):
    r = pair_row(0)
    del r["x_text"]
    with pytest.raises(RunConfigError, match="lacks"):
        read_pairs(write_pairs(tmp_path / "a.jsonl", [r]))
    with pytest.raises(RunConfigError, match="two rows"):
        read_pairs(write_pairs(tmp_path / "b.jsonl", [pair_row(0), pair_row(0)]))
    with pytest.raises(RunConfigError, match="no pairs"):
        read_pairs(write_pairs(tmp_path / "c.jsonl", []))
