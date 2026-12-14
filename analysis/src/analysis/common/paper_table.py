"""The paper table every score source reads: starts_choice's input files (data/inputs/papers_<part>_v3.jsonl), which
hold, for each of the 9,108 papers, split v3's part, group, citation bin and author block, the true authors, and Step
1's greedy answer of Qwen3-32B. One table for every authorship experiment, so every method is scored against the same
true authors, in the same bins and author blocks (the user, 2026-12-14: one scoring for all of them). A source of
another experiment checks its own papers against the table (``check_same_papers``) before it scores anything.

The two keys of an experiment-file section that name the table (TABLE_KEYS, both required):

    folder    the experiment folder whose input files are the table (starts_choice)
    inputs    its input files (data/inputs/), in the order the papers are read

A forced-starts section holds the two keys itself (``check_table_keys``); a steering or a gen-select section names the
table in a nested mapping, ``paper_table``, with the two keys and nothing else (``check_table_section``).
"""

from __future__ import annotations

from shared_core.common.config import ConfigError, check_keys, path
from shared_core.common.files import sha256_file
from shared_core.common.runs import UpstreamError, file_entry
from starts_choice.answer.results import load_inputs

from .experiment import reading, sibling_folder

TABLE_KEYS = ("folder", "inputs")
PAPER_FIELDS = ("paper_id", "part", "group", "citation_bin", "block_id", "greedy_text", "greedy_finish")   # + authors


def check_table_keys(spec: dict, where: str) -> None:
    """Refuse (ConfigError) a section whose ``folder`` or ``inputs`` do not fit (module docstring); the keys themselves
    are checked by the caller (common.experiment.load_section)."""
    sibling_folder(spec["folder"])
    files = spec["inputs"]
    if not (isinstance(files, list) and files and all(isinstance(f, str) and f.strip() for f in files) and len(set(files)) == len(files)):
        raise ConfigError(f"{where}: inputs must be a list of different file names of the folder's data/inputs/")


def check_table_section(section: dict | None, where: str) -> None:
    """Refuse (ConfigError) the nested mapping of a section that names the table (its ``paper_table``) unless it is a
    mapping with TABLE_KEYS, both and nothing else, whose values fit (``check_table_keys``). ``where``: the file, the
    section and the key (x.yaml: source: paper_table), for the messages."""
    table = check_keys(section, TABLE_KEYS, where)
    missing = [k for k in TABLE_KEYS if k not in table]
    if missing:
        raise ConfigError(f"{where}: missing keys {missing} (every key is required)")
    check_table_keys(table, where)


def load_paper_table(folder: str, inputs: list[str]) -> dict:
    """``{"papers": every paper of the input files in their order (PAPER_FIELDS and ``authors``, the true authors),
    "inputs": the files' run.json entries, "sha256": their sha256, in the files' order}``. A missing file is refused
    (ConfigError)."""
    with reading(folder):
        files = [path("data") / "inputs" / f for f in inputs]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise ConfigError(f"input files missing: {missing}")
        papers = [{**{k: p[k] for k in PAPER_FIELDS}, "authors": list(p["gold"]["authors"])} for p in load_inputs(files)]
        return {"papers": papers, "inputs": [file_entry(f) for f in files], "sha256": [sha256_file(f) for f in files]}


def check_same_papers(table: list[dict], theirs: dict[str, list[str]], what: str) -> None:
    """Refuse (UpstreamError) when ``theirs`` ({paper: its true authors} as another experiment's files give them) names
    a paper the table lacks, or gives a paper other true authors than the table: the scores would then be taken
    against other authors than the method's own run was made with. ``what``: the file or run, for the message."""
    mine = {p["paper_id"]: p["authors"] for p in table}
    unknown = sorted(set(theirs) - set(mine))
    if unknown:
        raise UpstreamError(f"{what}: {len(unknown)} paper(s) are not in the paper table (the first: {unknown[0]})")
    other = sorted(pid for pid, authors in theirs.items() if list(authors) != mine[pid])
    if other:
        raise UpstreamError(f"{what}: {len(other)} paper(s) have other true authors than the paper table (the first: {other[0]})")
