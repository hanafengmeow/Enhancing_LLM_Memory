"""data/INDEX.md: one row per run, rebuilt from every run.json under data/runs/ whenever a run card is written
(runs.write_run_card) and when common/git/publish.py merges two clones' runs, keeping the committed rows of other
clones' runs that are not in git. Never edited by hand, except to remove the row of an abandoned run that is not in git
once its folder is deleted (no clone can tell that from its own data/runs/)."""

from __future__ import annotations

import json
from pathlib import Path

from .files import write_text_atomic
from .git.git_cli import git, tracked_files
from .runs import RUN_CARD, runs_root
from .shards import SHARDS_FIELD, shard_of_card

INDEX_FILE = "INDEX.md"
NOT_IN_GIT_MARK = " (not in git; status "         # the run folder cell of a run whose run.json is not in git
INDEX_HEADER = ("# Index of runs\n\n"
                "One row per run, oldest first. The run folder holds `run.json` (all settings) and a\n"
                "`README.md` that explains every file and column. Rebuilt from the run.json files by\n"
                "`src/elm/common/index.py` whenever a run card is written, keeping the rows of other clones'\n"
                "runs that are not in git; never edit it by hand, except to remove the row of an abandoned\n"
                "run that is not in git once its folder is deleted.\n"
                "A run folder without a link is not in git: a run is committed only once it is complete,\n"
                "so it is still being written or waits in the clone that wrote it. A stage run in shards\n"
                "(`--shard K/N`, common/shards.py) shows each shard as `<stage>, shard K of N` (raw data, never an\n"
                "upstream) and the merged run as `<stage>, merged from N shards`.\n\n"
                "| Date | Stage | Run folder | Model | Papers | Result in one line |\n"
                "|------|-------|------------|-------|--------|--------------------|\n")


def _row_key(line: str) -> tuple[str, str, str] | None:
    """(date, stage, run folder name) of an index row, or None for a line that is not one."""
    if not line.startswith("| 20"):
        return None
    cols = [c.strip() for c in line.strip().strip("|").split("|")]
    if len(cols) < 3:
        return None
    folder = cols[2]
    name = folder[1:folder.index("]")] if folder.startswith("[") and "]" in folder else folder.split(" (")[0]
    return cols[0], cols[1].split(",")[0].strip(), name


def committed_rows(data: Path) -> list[tuple[str, str, str, str]]:
    """The rows of the last commit's data/INDEX.md whose run is not in git ("(not in git; ...)": another clone's run),
    as (date, stage, run folder name, line); none outside a git repository or before the first commit of the file. A
    committed row with a link is left out: its run is in git, so a clone that lacks the folder had it deleted. In a
    rebase HEAD is the upstream side (GitHub's copy)."""
    try:
        p = git(data, "show", f"HEAD:./{INDEX_FILE}", check=False)
    except OSError:
        return []
    if p.returncode != 0:
        return []
    return [(*key, line) for line in p.stdout.splitlines() if (key := _row_key(line)) and NOT_IN_GIT_MARK in line]


def rebuild_index() -> Path:
    """Write data/INDEX.md from every run.json under data/runs/: one row per run, sorted by date,
    stage and run id. A run whose run.json is not in git's index (being written, or finished and not committed yet)
    gets no link, since its folder is not on GitHub, and says so with its status; publish stages a run before it
    rebuilds the index, so the committed copy links every run it holds. Outside a git repository every run is linked.
    The last commit's rows of runs that are not in git and that this clone does not hold are kept as they are: they
    are another clone's runs (2026-12-07: AICR's sync dropped the 8 steer shards that only Explorer's clone holds;
    code-review: the laptop and Delta dropped them the same way). A committed run (a linked row) that is gone here was
    deleted, so its row goes too; the row of an abandoned run that is not in git is removed by hand."""
    root = runs_root()
    data = root.parent                                   # data/: the links are relative to INDEX.md
    tracked = tracked_files(data, root.relative_to(data).as_posix()) if root.is_dir() else None
    rows = []
    for card_file in sorted(root.rglob(RUN_CARD)) if root.is_dir() else []:
        run_dir = card_file.parent
        card = json.loads(card_file.read_text(encoding="utf-8"))
        stage = run_dir.relative_to(root).parts[0]
        rel = run_dir.relative_to(data).as_posix()
        result = str(card.get("one_line_result") or "(not summarised yet)").replace("|", "/")
        n_papers = card.get("n_papers")
        in_git = tracked is None or card_file.relative_to(data).as_posix() in tracked
        folder = f"[{run_dir.name}]({rel}/)" if in_git else f"{run_dir.name}{NOT_IN_GIT_MARK}{card.get('status')})"
        shard = shard_of_card(card)
        shown = (f"{stage}, shard {shard[0]} of {shard[1]}" if shard else
                 f"{stage}, merged from {len(card[SHARDS_FIELD])} shards" if card.get(SHARDS_FIELD) else stage)
        rows.append((str(card.get("date", "")), stage, run_dir.name,
                     f"| {card.get('date', '')} | {shown} | {folder} | {card.get('model', '')} | "
                     f"{'' if n_papers is None else n_papers} | {result} |"))
    held = {(r[1], r[2]) for r in rows}
    rows += [r for r in committed_rows(data) if (r[1], r[2]) not in held]
    index = data / INDEX_FILE
    write_text_atomic(index, INDEX_HEADER + "".join(r[-1] + "\n" for r in sorted(rows)))
    return index
