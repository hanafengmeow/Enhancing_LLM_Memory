"""Read-only use of the old team's code (elm.authorship.distractors.old_team)."""

import sys

from elm.authorship.distractors.old_team import distractor_builder, import_old_team
from elm.common.config import path


def test_old_repo_is_imported_without_writing_bytecode(builder):
    import_old_team()
    assert sys.dont_write_bytecode is True and str(path("old_repo") / "src") in sys.path


def test_builder_draws_are_seeded_per_paper(builder, eval_papers, paper):
    again = distractor_builder(eval_papers, seed=42)
    a, b = builder.random_field(paper), again.random_field(paper)
    assert a.options == b.options and a.correct_index == b.correct_index
