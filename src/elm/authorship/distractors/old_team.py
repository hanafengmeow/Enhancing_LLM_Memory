"""Read-only use of the old team's own code (``dua.recognition``), imported from their repo
(base.yaml -> paths.old_repo), so the wrong MC options are built exactly as in the paper.

The old repo is never written to: ``sys.dont_write_bytecode`` stops Python from
creating ``__pycache__`` folders inside it.
"""

from __future__ import annotations

import sys

from ...common.config import path


def import_old_team() -> None:
    """Put the old repo's src/ on sys.path, read-only."""
    old_src = path("old_repo") / "src"
    if not old_src.is_dir():
        raise FileNotFoundError(f"old repo not found at {old_src} (see base.yaml -> paths.old_repo)")
    sys.dont_write_bytecode = True  # must be set BEFORE the import
    if str(old_src) not in sys.path:
        sys.path.insert(0, str(old_src))


def distractor_builder(all_papers: list[dict], seed: int):
    """The old team's ``DistractorBuilder``. Its field pools are built from ALL
    papers on purpose (the same pools as in the paper). Its random draws are
    seeded per paper and mode, so the order of the calls does not matter."""
    import_old_team()
    from dua.recognition.distractors import DistractorBuilder, build_field_pools  # noqa: E402
    return DistractorBuilder(build_field_pools(all_papers), seed=seed)
