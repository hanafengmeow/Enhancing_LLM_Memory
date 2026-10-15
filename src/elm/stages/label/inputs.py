"""The label run's inputs and whether they fit together (data.md: the upstream runs agree with each other and
with the input files, otherwise the run is refused):

    input_hashes()                  the sha256 of the prepared files behind the labels, recorded in run.json
    check_gap_filter_run(gap, flt)  the gap run scored the own first names of the label's filter run
    check_inputs(flt, gap, hashes)  the papers file is the one the runs read; the gap run's candidate lists 0-3
                                    are the filter run's team options (plan v3 section 5)

Worked example. The filter run asked the team items of mc_team.jsonl with sha256 a370..., the gap run scored the
candidates of candidates.jsonl with sha256 a0c1...; both are the files data/prepared/ holds now, so the lists are
compared paper by paper: candidates 0-3 of every paper must be its team item's options 0-3 (the true list, then
the three false lists the question showed), so the margins' first three false teams are the question's. After a
rebuild of candidates.jsonl the gap run's recorded hash no longer matches and the label run is refused until the
runs and the files fit again (a new gap run, or the prepared files of the runs' build).
"""

from __future__ import annotations

from pathlib import Path

from ...common import runs
from ...common.files import sha256_file
from ..prepare.results import KIND_TEAM, candidates_file, load_candidates, load_mc_team, mc_team_file, papers_file


def input_hashes() -> dict:
    """The sha256 of the prepared files behind a label run (None for a file that is not built): papers_9108.csv
    (read here for every paper's citation bin and field), mc_team.jsonl (the filter run's team items) and
    candidates.jsonl (the gap run's lists). The label run records them in its settings; the split compares the
    papers hash with the file it reads."""
    def sha(file: Path):
        return sha256_file(file) if file.exists() else None
    return {"papers_sha256": sha(papers_file()), "mc_team_sha256": sha(mc_team_file()),
            "candidates_sha256": sha(candidates_file())}


def _settings(run_dir: Path) -> dict:
    return (runs.read_run_card(run_dir) or {}).get("settings") or {}


def check_gap_filter_run(gap_dir: Path, filter_dir: Path) -> None:
    """Refuse a gap run whose recorded filter run (run.json -> settings.filter_run, the run whose own first
    names it scored) is not ``filter_dir``, or that records none: its ``own_margin`` would mix the first
    names of one filter run with the open answers and multiple choice of another."""
    recorded = _settings(gap_dir).get("filter_run")
    if not recorded:
        raise runs.UpstreamError(f"gap run {runs.run_ref(gap_dir)} records no filter run (run.json -> settings.filter_run): "
                                 f"it cannot be shown to come from {runs.run_ref(filter_dir)}")
    if runs.run_ref(runs.resolve_run(recorded)) != runs.run_ref(filter_dir):
        raise runs.UpstreamError(f"gap run {runs.run_ref(gap_dir)} scored the own first names of filter run {recorded}, "
                                 f"this label run reads filter run {runs.run_ref(filter_dir)}: own_margin would mix two runs")


def _same(run_dir: Path, key: str, recorded, now, what: str) -> None:
    if recorded != now:
        raise runs.UpstreamError(
            f"{runs.run_ref(run_dir)} records {key} = {recorded!r}, but data/prepared/ holds {what} with sha256 {now!r}: "
            "the labels would join the run's rows with other files. Use the prepared files the run read (its build), "
            "or a run made from the files there now.")


def check_inputs(filter_dir: Path, gap_dir: Path | None, hashes: dict) -> dict | None:
    """Refuse (UpstreamError) upstream runs that do not fit each other or the prepared files ``hashes`` describes
    (``input_hashes``): the filter run's ``settings.papers_sha256`` must be today's papers_9108.csv, from which the
    labels take every paper's citation bin and field (a run that records none is refused: it cannot be shown to
    fit). With a gap run also its ``papers_sha256``; then its ``candidates_sha256`` and the filter run's team items
    (``settings.items_sha256.team``) must be the files data/prepared/ holds now, and in them candidates 0-3 of
    every paper must equal the options of its team item (``check_candidate_lists``). Returns ``checks.candidate_lists``
    (None without a gap run)."""
    flt = _settings(filter_dir)
    _same(filter_dir, "settings.papers_sha256", flt.get("papers_sha256"), hashes["papers_sha256"], "papers_9108.csv")
    if gap_dir is None:
        return None
    gap = _settings(gap_dir)
    _same(gap_dir, "settings.papers_sha256", gap.get("papers_sha256"), hashes["papers_sha256"], "papers_9108.csv")
    _same(filter_dir, f"settings.items_sha256.{KIND_TEAM}", (flt.get("items_sha256") or {}).get(KIND_TEAM),
          hashes["mc_team_sha256"], "mc_team.jsonl")
    _same(gap_dir, "settings.candidates_sha256", gap.get("candidates_sha256"), hashes["candidates_sha256"], "candidates.jsonl")
    return check_candidate_lists(load_candidates(), load_mc_team())


def check_candidate_lists(candidates: dict[str, dict], items: dict[str, dict]) -> dict:
    """``{paper_id: candidates row}`` against ``{paper_id: team item}``: for every paper in both, the first
    candidate lists must be the item's options in their canonical order (the true list, then the three false
    lists the question showed). Refused (UpstreamError) at the first paper where they differ, naming it; returns
    the papers compared and those of only one file (counted, not refused: a paper without an item has no team
    outcome anyway)."""
    both = [pid for pid in candidates if pid in items]
    for pid in both:
        options = [list(x) for x in items[pid]["options"]]
        if [list(x) for x in candidates[pid]["lists"][:len(options)]] != options:
            raise runs.UpstreamError(f"paper {pid}: the gap run's first {len(options)} candidate lists are not the options of "
                                     "its team item, so its margins would not compare the true list with the question's false lists")
    return {"n_compared": len(both), "n_candidates_only": len(candidates) - len(both), "n_items_only": len(set(items) - set(candidates))}
