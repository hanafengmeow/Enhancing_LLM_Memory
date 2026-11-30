"""The test rule of a steer run (docs/experiment_design.md step 7; user, 2026-10-22), as refusals: a run on the
test part names exactly one setting id in ``grid.settings`` (``check_test_part``, before the model is loaded), that
setting was never run on the test part of the same split (``finished_test_runs``), and the grid expands to exactly
that one real +v setting (``check_test_settings``, after ``expand_grid``: Gemini audit PE-3, 2026-11-30). Moved here
from pipeline.py on 2026-11-30, unchanged but for ``check_test_settings`` (pipeline.py had passed its size limit)."""

from __future__ import annotations

from pathlib import Path

from ...common import runs
from ...common.config import ConfigError
from ...common.prereg import load_prereg
from ...common.shards import shard_of_name, shard_tag
from ..split.results import TEST
from .results import STAGE, eligible_ids, load_grid
from .settings import Setting


def finished_test_runs(split_sha: str, own_run: str | None = None) -> list[str]:
    """The complete steer runs under data/runs/steer/ on the test part of the split with this sha256 (smoke tests,
    ``limit`` set, left out: they come before the test). ``own_run``: the folder name of the run being written or
    merged now; its own shards (``<own_run>.shard<K>of<N>``, common/shards.py) are left out, since the shards of
    one sharded test run are its parts, not a second test."""
    root = runs.runs_root() / STAGE
    out = []
    for card_file in sorted(root.glob(f"*/{runs.RUN_CARD}")) if root.is_dir() else []:
        name = card_file.parent.name
        if own_run and shard_of_name(name) and name == shard_tag(own_run, shard_of_name(name)):
            continue
        card = runs.read_run_card(card_file.parent) or {}
        s = card.get("settings") or {}
        if (card.get("status") == runs.COMPLETE and TEST in (s.get("parts") or []) and s.get("split_sha256") == split_sha
                and s.get("limit") is None):
            out.append(runs.run_ref(card_file.parent))
    return out


def check_test_part(parts, grid: dict, prereg: str | Path | None, split_sha: str, own_run: str | None = None) -> dict | None:
    """The test rule as a refusal (code.md; docs/experiment_design.md step 7, user 2026-10-22, replacing plan v3
    section 7 and audit STE-F3's "prereg filled, once per split"): a run on the test part names exactly one setting
    id in ``grid.settings``, and that id was never run on the test part of the same split (``finished_test_runs``;
    a complete full test run that holds it among its real +v settings, grid.json, refuses; its own smoke test and
    its own shards, ``own_run``, do not count). So another method is tested on the same test papers, and CAA's test
    run is its baseline. A ``prereg`` file, when the experiment names one, is read as before (common/prereg: filled
    and naming this setting) and its entry returned for run.json; without the key nothing is required and None is
    returned (also off the test part)."""
    if TEST not in parts:
        return None
    named = list(grid.get("settings") or [])
    if len(named) != 1:
        raise ConfigError(f"a run on the test part names exactly one setting id in grid.settings (docs/experiment_design.md "
                          f"step 7); it names {named}")
    entry = load_prereg(prereg, require_setting=True) if prereg else None
    if entry and named != [entry["setting_id"]]:
        raise ConfigError(f"{entry['file']} names the setting {entry['setting_id']}; grid.settings names {named}")
    again = [ref for ref in finished_test_runs(split_sha, own_run) if named[0] in eligible_ids(load_grid(ref))]
    if again:
        raise runs.RunConfigError(f"the setting {named[0]} was already run on the test part of this split ({', '.join(again)}): "
                                  "the same setting is never run twice on the test part of a split (docs/experiment_design.md step 7)")
    return entry


def check_test_settings(parts, grid: dict, settings: list[Setting]) -> None:
    """The test rule again on the settings the grid expanded to (Gemini audit PE-3, 2026-11-30): ``check_test_part``
    reads ``grid.settings`` before ``expand_grid``, and a run that continues another (``from_run``) crosses the named
    setting with ``grid.positions`` (and ``grid.signs``), so one named id could run as several real +v settings, or
    as one under another id that the "never twice" check never looked up. On the test part the expanded settings
    must hold exactly one real +v setting, the one named (its -v sign control and the cell's controls may run)."""
    if TEST not in parts:
        return
    plus = sorted({s.setting_id for s in settings if s.is_eligible})
    named = list(grid.get("settings") or [])
    if plus != named:
        raise ConfigError(f"a run on the test part pushes exactly the one real +v setting named in grid.settings {named} "
                          f"(docs/experiment_design.md step 7); the grid expands to {plus} (grid.positions or grid.signs "
                          "cross it with more)")
