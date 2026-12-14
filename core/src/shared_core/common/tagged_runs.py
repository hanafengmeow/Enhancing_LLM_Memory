"""A step's runs found by their tag: a step that reads another step's run names it by the tag its experiment file
gives, whatever the date in the run folder's name (``<date>_<model>_<tag>``). Copied from
starts_choice/src/starts_choice/common/tagged_runs.py (runs_of_tag, run_of_tag) on 2026-12-14, because a second
folder keeps its own copy (analysis/src/analysis/final_answer/results.py run_of_tag); .claude/rules/code.md: a
helper two folders need goes into the core. Both folders switch to this one and drop their copies. The one change:
the refusal names the model ("... under lists/ of model qwen3-32b ...")."""

from __future__ import annotations

from pathlib import Path

from .config import runs_dir
from .runs import COMPLETE, UpstreamError, model_slug, read_run_card, run_ref


def runs_of_tag(step: str, model: str, tag: str) -> tuple[list[Path], list[Path]]:
    """``(the complete runs, the other runs)`` of ``step`` whose folder is ``<date>_<model>_<tag>``, each in the order
    of the folder names. ``model``: a key of models.yaml. A tag that only starts with ``tag`` (``<tag>-smoke5``) is
    another tag."""
    mine = [p for p in sorted(runs_dir(step).glob("*")) if p.is_dir() and p.name.split("_", 2)[1:] == [model_slug(model), tag]]
    done = [p for p in mine if (read_run_card(p) or {}).get("status") == COMPLETE]
    return done, [p for p in mine if p not in done]


def run_of_tag(step: str, model: str, tag: str) -> Path:
    """The one complete run of ``step`` tagged ``tag`` for ``model``, whatever its date. UpstreamError when there is
    none or more than one."""
    done, _ = runs_of_tag(step, model, tag)
    if len(done) != 1:
        raise UpstreamError(f"{len(done)} complete runs tagged {tag} under {step}/ of model {model} (exactly one is "
                            "needed)" + (": " + ", ".join(run_ref(p) for p in done) if done else ""))
    return done[0]
