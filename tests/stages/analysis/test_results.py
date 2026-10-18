"""The files of an analysis run (stages/analysis/results.py): one csv per entry, named by the entry id, every column
listed; the loaders give None for a skipped entry and the reasons from run.json."""

import json

from elm.stages.analysis.results import (COLUMNS, ENTRIES, EXAMPLE_ENTRIES, POSITIONS, WRITTEN_COLUMNS, entry_file, load_entry,
                                         load_skipped)


def test_one_file_per_entry():
    assert entry_file("A1") == "a1.csv" and entry_file("B4", POSITIONS) == "b4_positions.csv"
    assert set(COLUMNS) == set(ENTRIES) and len(WRITTEN_COLUMNS) == len(ENTRIES) + 1
    assert EXAMPLE_ENTRIES == tuple(e for e in ENTRIES if e[0] in "ABD")   # C and E entries show no answer text


def test_loaders(tmp_dir):
    (tmp_dir / "a1.csv").write_text("bin,n\n0-2,3\n")
    (tmp_dir / "run.json").write_text(json.dumps({"skipped": {"C3": "no noise re-run"}}))
    assert load_entry(tmp_dir, "A1")["bin"].tolist() == ["0-2"]          # bins stay text
    assert load_entry(tmp_dir, "B2") is None
    assert load_skipped(tmp_dir) == {"C3": "no noise re-run"}
