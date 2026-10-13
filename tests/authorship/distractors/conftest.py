"""Fixtures of the distractor tests: the old team's builder over the real 9,108-paper pools."""

import pytest

from elm.common.config import path


@pytest.fixture(scope="session")
def eval_papers():
    from elm.authorship.papers import load_eval_sample
    return load_eval_sample()


@pytest.fixture(scope="session")
def builder(eval_papers):
    if not (path("old_repo") / "src").is_dir():
        pytest.skip("the old team's repo is not on this machine")
    from elm.authorship.distractors.old_team import distractor_builder
    return distractor_builder(eval_papers, seed=42)


@pytest.fixture(scope="session")
def paper(eval_papers):
    """A real paper with three authors."""
    return next(p for p in eval_papers if len(p["authors"]) == 3)
