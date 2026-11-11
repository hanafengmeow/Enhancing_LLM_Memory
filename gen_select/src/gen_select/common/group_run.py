"""The check every step that asks questions about a Step 2 (group) run makes before it opens a run folder: the run's
file is here (fetched from Hugging Face when only its card is: fetch.py), the run is complete, it was made with the
same model, it ranked its lists (or its people) by the rule the step names (when the step names one), and its sample run was made
from the papers file the step reads titles and years from (sha256 equal). Used by the select step and the choose step
(moved here from select/pipeline.py on 2026-10-31, so the two never hold two copies: code.md "Reuse").

It reads the group run through the group step's results.py (its file name and step name), the one way to read a
step's output (code.md "Layers")."""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import sha256_file
from shared_core.common.runs import UpstreamError, read_run_card, resolve_run

from ..group.results import GROUPS_FILE, RANKED_LISTS, STEP as GROUP_STEP
from .fetch import complete_run_here


def check_group_run(group_run: str, model: str, rule: str | None, papers_file: Path, ranked: str = RANKED_LISTS) -> Path:
    """The folder of the Step 2 run ``group_run`` when it fits (module docstring); ``rule`` None: no ranking rule is
    needed (the options are taken in the order first written); ``ranked``: the run setting that must name the rule
    (group.results RANKED_LISTS for a rule of the lists, RANKED_PEOPLE for one of the people; a run made before the
    people's rules has no such setting and is refused). UpstreamError otherwise."""
    d = complete_run_here(group_run, GROUP_STEP, GROUPS_FILE)
    s = (read_run_card(d) or {}).get("settings") or {}
    if s.get("model") != model:
        raise UpstreamError(f"{group_run} was made with {s.get('model')!r}, this run names {model!r}")
    if rule is not None and rule not in (s.get(ranked) or []):
        raise UpstreamError(f"{group_run} has {ranked} {s.get(ranked)}, not {rule!r}")
    sample = (read_run_card(resolve_run(s["sample_run"])) or {}).get("settings") or {}
    if sample.get("papers_sha256") != sha256_file(papers_file):
        raise UpstreamError(f"{s['sample_run']} was made from another papers file than {papers_file.name}")
    return d
