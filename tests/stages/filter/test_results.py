"""What a filter run leaves for the later stages (elm.stages.filter.results), on the real runs."""

import pytest

from elm.common.config import runs_dir
from elm.stages.filter import results

REAL = "filter/2026-10-05_qwen3-32b_full"
pytestmark = pytest.mark.skipif(not (runs_dir("filter") / "2026-10-05_qwen3-32b_full").is_dir(),
                                reason="the Qwen3-32B filter run is not on this machine")


def test_list_runs_finds_the_runs_with_both_answer_files():
    names = [p.name for p in results.list_runs()]
    assert "2026-10-05_qwen3-32b_full" in names and names == sorted(names)


def test_load_groups_and_answers_by_run_id():
    groups = results.load_paper_groups(REAL)
    assert len(groups) == 9108 and tuple(groups.columns) == results.GROUP_COLUMNS
    some = groups["paper_id"].head(3).tolist()
    answers = results.load_open_answers(REAL, paper_ids=some)
    assert set(answers) == set(some) and all(isinstance(t, str) for t in answers.values())
