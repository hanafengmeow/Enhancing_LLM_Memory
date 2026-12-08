"""Checks a step makes on the run it reads its options from, before anything is written. Used by the people step (it
reads a lists run) and the choose step (it reads a lists run or a people run)."""

from __future__ import annotations

from shared_core.common.runs import UpstreamError


def check_options_run(run: dict, ref: str, ids: list[str], papers_sha256: list[str]) -> None:
    """Refuse (UpstreamError) an options run that is not of exactly these input files and papers: its options are then
    not the options of the papers read here (data.md: upstream runs agree on the inputs' sha256). ``run``: ``{"card",
    "options": {paper: rows}}`` as a step's ``load_options`` returns it (lists.results, people.results); ``ref``: its
    run reference, for the message; ``ids``: the papers of the input files read here; ``papers_sha256``: their files'."""
    theirs = [e.get("sha256") for e in run["card"].get("inputs") or []]
    if theirs != papers_sha256:
        raise UpstreamError(f"{ref}: its input files have the sha256 {[s[:8] if s else s for s in theirs]}, the input files "
                            f"read here {[s[:8] for s in papers_sha256]}")
    n = run["card"]["settings"].get("n_papers")
    strangers = [pid for pid in run["options"] if pid not in set(ids)]
    if n != len(ids) or strangers:
        raise UpstreamError(f"{ref}: a run of {n} papers ({len(strangers)} of them not in the input files), the input "
                            f"files hold {len(ids)}")
