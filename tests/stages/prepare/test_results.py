"""What Step 0 leaves for the later stages (elm.stages.prepare.results)."""

import pytest

from elm.common.config import prepared_dir
from elm.stages.prepare.results import (
    WRITTEN_COLUMNS, candidates_file, coauthors_file, load_candidates, load_mc_items, load_mc_team, load_mc_team_b,
    mc_file, mc_team_b_file, mc_team_file, papers_file,
)


def test_file_names_follow_the_layout():
    assert papers_file() == prepared_dir() / "papers_9108.csv"
    assert mc_file("random_field") == prepared_dir() / "mc_random_field.jsonl"
    assert mc_team_file() == prepared_dir() / "mc_team.jsonl"
    assert mc_team_b_file() == prepared_dir() / "mc_team_b.jsonl"
    assert candidates_file() == prepared_dir() / "candidates.jsonl"
    assert coauthors_file() == prepared_dir() / "coauthors.jsonl"
    assert {"mc_team.jsonl", "mc_team_b.jsonl", "candidates.jsonl"} <= set(WRITTEN_COLUMNS)
    assert WRITTEN_COLUMNS["mc_team_b.jsonl"] == (*WRITTEN_COLUMNS["mc_team.jsonl"], "first_draw_sources")


def test_team_loaders_give_a_dict_by_paper_id_or_nothing_while_unbuilt():
    for loaded, file in ((load_mc_team(), mc_team_file()), (load_mc_team_b(), mc_team_b_file()),
                         (load_candidates(), candidates_file())):
        assert isinstance(loaded, dict) and (bool(loaded) == file.exists())
        assert all(pid == row["paper_id"] for pid, row in loaded.items())


def test_missing_mode_file_is_skipped_with_a_note(capsys):
    if not mc_file("random_field").exists():
        pytest.skip("data/prepared is empty")
    items = load_mc_items(["random_field", "mode_without_a_file"])
    assert list(items) == ["random_field"]
    assert "skipped for now" in capsys.readouterr().out
    assert len(items["random_field"]) == 9108
