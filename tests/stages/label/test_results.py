"""What a label run leaves, and the loaders of the filter and gap files (elm.stages.label.results)."""

import json

from elm.stages.filter.results import MC_FILE, OPEN_FILE
from elm.stages.label import results


def test_upstream_loaders(toy):
    opens = results.load_open_rows(toy.filter_run)
    assert len(opens) == 21 and opens["paper_id"].is_unique and {"m", "hr2", "fa1"} <= set(opens.columns)
    mc = results.load_mc_rows(toy.filter_run)
    assert len(mc) == 21 * 4 and set(mc["kind"]) == {"team"}
    assert results.load_mc_rows(toy.filter_run, kind="coauthor").empty
    cands = results.load_candidate_logp(toy.gap_run)
    assert set(cands) == {"a01", "b1", "c3"} and len(cands["a01"]) == 8 and len(cands["c3"]) == 1


def test_loaders_take_the_last_row_of_a_repeated_paper_and_rows_without_a_kind(toy):
    rows = [{"paper_id": "p", "m": 0}, {"paper_id": "p", "m": 2}]
    mcs = [{"paper_id": "p", "order_index": 0, "probs": None}]            # no kind: counts as team
    run = toy.write_run(toy.dir / "dup", {OPEN_FILE: rows, MC_FILE: mcs})
    assert results.load_open_rows(run)["m"].tolist() == [2]
    assert len(results.load_mc_rows(run)) == 1
    assert results.load_open_rows(toy.dir / "missing").empty and results.load_candidate_logp(toy.dir / "missing") == {}


def test_written_columns_and_constants():
    assert set(results.WRITTEN_COLUMNS) == {results.LABELS_FILE, results.BINS_FILE}
    assert results.PASSING == ("strong", "pass") and set(results.PASSING) <= set(results.OUTCOMES)
    assert results.GROUPS == ("guard", "target", "control", "excluded")
    assert json.dumps(results.RECALL_LEVELS) == '["R0", "R1", "R2"]'
