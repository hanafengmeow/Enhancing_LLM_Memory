"""The runs of one step that carry a tag: a step that reads another step's run names it by the tag its experiment
file gives, whatever the date in the run folder's name (``<date>_<model>_<tag>``). Used by the answer step's shards
(answer.results.shard_runs) and by the judge run the lists step reads (judge.results.run_of_tag)."""

from __future__ import annotations

from pathlib import Path

from shared_core.common.config import runs_dir
from shared_core.common.runs import COMPLETE, model_slug, read_run_card


def runs_of_tag(step: str, model: str, tag: str) -> tuple[list[Path], list[Path]]:
    """``(the complete runs, the other runs)`` of ``step`` whose folder is ``<date>_<model>_<tag>``, each in the order
    of the folder names. ``model``: a key of models.yaml. A tag that only starts with ``tag`` (``<tag>-smoke5``) is
    another tag."""
    mine = [p for p in sorted(runs_dir(step).glob("*")) if p.is_dir() and p.name.split("_", 2)[1:] == [model_slug(model), tag]]
    done = [p for p in mine if (read_run_card(p) or {}).get("status") == COMPLETE]
    return done, [p for p in mine if p not in done]
