"""A's export read through git at the pinned commit: the stored copies and the stored records are what A's own code
produces there. Skipped when the commit is not in the repository (the stored copies are still tested)."""

import json
from pathlib import Path

import pytest

from experimental.selector_v3b import sources
from experimental.selector_v3b.interface import a_source

HERE = Path(__file__).parent


def test_the_stored_copies_and_records_are_what_as_code_produces_at_the_commit():
    usable, reason = a_source.state()
    if not usable:
        pytest.skip(reason)
    live = a_source.run()
    stored_items = [json.loads(line) for line in (HERE / "a_fixtures_for_b.jsonl").read_text().splitlines()]
    golden = json.loads((HERE / "a_records_golden.json").read_text())
    assert live["items"] == stored_items and len(stored_items) == 5
    assert live["schema"] == json.loads((HERE / "a_schema_selector_v3_1.json").read_text())
    assert live["candidate_records"] == golden["candidate_records"] and len(golden["candidate_records"]) == 11
    assert live["pair_records"] == golden["pair_records"] and len(golden["pair_records"]) == 8


def test_only_the_pinned_files_are_read_and_all_of_them_are_as():
    files = sources.load_config()["a_interface"]["files"]
    assert all(p.startswith(("experimental/config/selector_v3a/", "experimental/src/experimental/selector_v3a/"))
               for p in files) and len(files) == 5


def test_a_file_that_is_not_at_the_commit_is_an_error_not_an_empty_read():
    usable, reason = a_source.state()
    if not usable:
        pytest.skip(reason)
    with pytest.raises(RuntimeError, match="not in this repository"):
        a_source.read("experimental/config/selector_v3a/no_such_file.json")
