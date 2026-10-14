"""What Step 0 leaves for the later stages (elm.stages.prepare.results)."""

import pytest

from elm.common.config import prepared_dir
from elm.stages.prepare.results import coauthors_file, load_mc_items, mc_file, papers_file


def test_file_names_follow_the_layout():
    assert papers_file() == prepared_dir() / "papers_9108.csv"
    assert mc_file("random_field") == prepared_dir() / "mc_random_field.jsonl"
    assert coauthors_file() == prepared_dir() / "coauthors.jsonl"


def test_missing_mode_file_is_skipped_with_a_note(capsys):
    if not mc_file("random_field").exists():
        pytest.skip("data/prepared is empty")
    items = load_mc_items(["random_field", "mode_without_a_file"])
    assert list(items) == ["random_field"]
    assert "skipped for now" in capsys.readouterr().out
    assert len(items["random_field"]) == 9108
