"""A vectors run built from the differences another vectors run already computed (``diffs_run``; the GPU pass
done once, docs/experiment_design.md step 4): the run of the largest paper combination (known + notsure +
recalled) computes every build paper's difference on the GPU; the runs of the smaller combinations read the rows
of their own build papers from it and need no model.

Refused before anything is read (``source_of``): a diffs run that is not complete, or was made with another
model, method, split, negatives rule, seed or state position, since its differences would then not be the ones this
run's settings describe, or whose differences file is not here (git-ignored: only the clone that computed it has it). The build texts are the diffs run's: its false lists (``records_of``; drawn over its whole
build set, so a paper shared by two combinations has the same lists and the same difference in both), its typical
norm, its model identity, and, when the checks run, its tune states. Every build paper of this run must be in it
(with a difference, or skipped there for want of false lists), else the run is refused.

Worked example: the run ``known + notsure + recalled`` holds 3,444 differences; the run ``known`` (2,840 build
papers) takes those 2,840 rows, in the order of its own build papers, and averages them.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...common import runs, upstream
from .diffs import DIFF, NEG, POS, diffs_file, load_collected, states_file
from .results import load_build_false_lists, load_typical_norm

# The settings of the diffs run that define its differences: they must equal this run's.
SAME_SETTINGS = ("model", "method", "split_sha256", "negatives", "seed", "position")


def source_of(diffs_run: str, model: str, smoke: bool, settings: dict, recorded_as) -> Path:
    """The folder of the diffs run after the checks of the module docstring (UpstreamError otherwise); ``settings``:
    this run's, ``recorded_as``: how a stored card is read with today's key names (pipeline.recorded_settings)."""
    src = upstream.check_upstream(diffs_run, model, smoke)
    theirs = recorded_as((runs.read_run_card(src) or {}).get("settings") or {})
    differ = [k for k in SAME_SETTINGS if theirs.get(k) != settings.get(k)]
    if differ:
        raise runs.UpstreamError(f"diffs run {runs.run_ref(src)} differs in {differ} ({ {k: theirs.get(k) for k in differ} } "
                                 f"vs this run's { {k: settings.get(k) for k in differ} }): its differences are not this run's")
    if theirs.get("diffs_run"):
        raise runs.UpstreamError(f"diffs run {runs.run_ref(src)} took its differences from {theirs['diffs_run']}: name that run")
    if not diffs_file(src, settings["method"]).exists():            # git-ignored: only the clone that ran it holds the file
        raise runs.UpstreamError(f"diffs run {runs.run_ref(src)} has no {diffs_file(src, settings['method']).name} here (the "
                                 "differences are git-ignored): fetch them from the Hugging Face backup, python "
                                 f"scripts/offsite/fetch.py --runs {runs.run_ref(src)} (docs/offsite_data.md)")
    return src


def records_of(src: Path, build: list[dict]) -> list[dict]:
    """The diffs run's build_false_lists records of ``build``, in its order; a build paper it lacks is refused."""
    recs = load_build_false_lists(src)
    missing = [p["paper_id"] for p in build if p["paper_id"] not in recs]
    if missing:
        raise runs.UpstreamError(f"diffs run {runs.run_ref(src)} lacks {len(missing)} of this run's {len(build)} build papers "
                                 f"(e.g. {missing[0]}): build the diffs run from a combination that holds them all")
    return [recs[p["paper_id"]] for p in build]


def tensors_of(src: Path, method: str, build: list[dict], tune: list[dict]) -> tuple[dict, dict | None, pd.DataFrame]:
    """``(diffs, states, typical)`` of this run from the diffs run: the stored dict of diffs.collect restricted to the
    build papers (rows in the order of ``build``; ``skipped`` = theirs among them; ``n_fallback`` = the diffs run's
    count, c1 has none), its tune states when this run keeps states (``tune``: the tune papers it would keep; refused
    when the diffs run kept none or others), else None, and its typical norm."""
    data = load_collected(diffs_file(src, method))
    row = {pid: i for i, pid in enumerate(data.get("paper_ids", []))}
    ids = [p["paper_id"] for p in build if p["paper_id"] in row]
    skipped = [p["paper_id"] for p in build if p["paper_id"] not in row]
    diffs = {**{k: v for k, v in data.items() if k not in (DIFF, POS, NEG)},
             "paper_ids": ids, "groups": [data["groups"][row[pid]] for pid in ids], "skipped": skipped,
             DIFF: data[DIFF][[row[pid] for pid in ids]]}
    states = None
    if tune:
        states = load_collected(states_file(src))
        if set(states.get("paper_ids", [])) != {p["paper_id"] for p in tune}:
            raise runs.UpstreamError(f"diffs run {runs.run_ref(src)} kept the states of {len(states.get('paper_ids', []))} tune "
                                     f"papers, not this run's {len(tune)} (its checks were off, or n_states_unknown differs): "
                                     "set checks: false here too, or give this run the diffs run's settings")
    return diffs, states, load_typical_norm(src)
