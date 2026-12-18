"""A's export read through git at each pinned commit: the stored copies and the stored records are what A's own code
produces there, for the first version (b9718da0, kept reproducible) and the current one. Skipped when a commit is
not in the repository (the stored copies are still tested)."""

import hashlib
import json
from pathlib import Path

import pytest

from experimental.selector_v3b import sources
from experimental.selector_v3b.interface import a_source

HERE = Path(__file__).parent
VERSIONS = sources.load_config()["a_interface"]["versions"]
CONFIG = "experimental/config/selector_v3a/"


def test_the_current_version_is_pinned_and_the_first_one_is_kept():
    cfg = sources.load_config()["a_interface"]
    assert cfg["current"] == "1546d2e0" and list(cfg["versions"]) == ["b9718da0", "1546d2e0"]
    assert a_source.version()[0] == "1546d2e0" and a_source.version("b9718da0")[0] == "b9718da0"
    with pytest.raises(KeyError, match="not a pinned version"):
        a_source.version("deadbeef")


@pytest.mark.parametrize("commit", list(VERSIONS))
def test_every_stored_copy_is_the_bytes_of_its_commit(commit):
    stored = HERE / f"a_{commit}"
    exported = [p for p in VERSIONS[commit] if p.startswith(CONFIG)]
    assert sorted(p.name for p in stored.iterdir()) == sorted([*(Path(p).name for p in exported), "records_golden.json"])
    for path in exported:
        assert hashlib.sha256((stored / Path(path).name).read_bytes()).hexdigest() == VERSIONS[commit][path]
    assert json.loads((stored / "records_golden.json").read_text())["a_commit"] == commit


@pytest.mark.parametrize("commit", list(VERSIONS))
def test_the_stored_records_are_what_as_code_produces_at_the_commit(commit):
    usable, reason = a_source.state(commit)
    if not usable:
        pytest.skip(reason)
    live, stored = a_source.run(commit), HERE / f"a_{commit}"
    golden = json.loads((stored / "records_golden.json").read_text())
    assert live["items"] == [json.loads(line) for line in (stored / "fixtures_for_b.jsonl").read_text().splitlines()]
    assert live["schema"] == json.loads((stored / "schema_selector_v3_1.json").read_text())
    assert live["candidate_records"] == golden["candidate_records"] and len(golden["candidate_records"]) == 11
    assert live["pair_records"] == golden["pair_records"] and len(golden["pair_records"]) == 8


def test_only_as_exported_files_and_its_three_modules_are_read():
    for files in VERSIONS.values():
        assert all(p.startswith((CONFIG, "experimental/src/experimental/selector_v3a/")) for p in files)


def test_a_file_that_is_not_at_the_commit_is_an_error_not_an_empty_read():
    usable, reason = a_source.state()
    if not usable:
        pytest.skip(reason)
    with pytest.raises(RuntimeError, match="not in this repository"):
        a_source.read(CONFIG + "no_such_file.json")
