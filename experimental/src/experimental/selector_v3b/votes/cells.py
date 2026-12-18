"""Stage B2, which cells and which rows: papers only, and only the three complete Paper B cells (design note
2026-12-18_selector_v3_inputs.md, B2).

    require_paper_b_cell  the inventory row of a complete Paper B cell; any other cell is unavailable, never a zero
    read_cell_shard       one shard's papers and windows from its pinned files, test-part papers dropped first

Worked example: the cell llama-3.3-70b K8 is complete (12 of 12 shards verified, pools identical to A's) and is
returned; qwen3-32b K8 (14 of 20 shards) raises sources.UnavailableCell. A shard that lists papers p1 (build) and p2
(test) returns p1 with its windows; p2 and its windows are dropped and counted in the filter log.
"""

from __future__ import annotations

import json

from shared_core.common.files import iter_lines

from .. import contract, sources

TASK = "starts_choice"
PAPERS_FILE, WINDOWS_FILE = "papers.jsonl.gz", "windows.jsonl.gz"


def require_paper_b_cell(model: str, k: int, cells: list[dict] | None = None) -> dict:
    """The inventory row of the Paper B cell of ``model`` and ``k``; sources.UnavailableCell unless it is complete."""
    return sources.require_complete(sources.load_cells() if cells is None else cells, TASK, model, k, "B")


def read_cell_shard(cell: dict, shard: int, evidence: dict, split: dict) -> dict:
    """``{"papers": {paper: its row}, "windows": {paper: its rows}, "log": FilterLog}`` of one shard, read from the
    index's two files (verified by bytes and sha256). A test-part paper is dropped before any of its rows is kept,
    with its windows; refused: a paper held twice or absent from the split, a window of a paper the shard does not
    list."""
    files = sources.cell_files(cell, evidence).get(shard)
    if not files or set(files) != {PAPERS_FILE, WINDOWS_FILE}:
        raise sources.SourceError(f"{cell['run_prefix']} shard {shard}: the index holds {sorted(files or [])}, "
                                  f"not {PAPERS_FILE} and {WINDOWS_FILE}")

    def rows(name: str):
        root, relative, _, _ = files[name]
        return (json.loads(line) for line in iter_lines(sources.pinned(root, relative, evidence)) if line.strip())

    log, listed, papers = contract.FilterLog(), set(), {}
    for r in rows(PAPERS_FILE):
        pid = r["paper_id"]
        if pid in listed:
            raise contract.ContractError(f"{cell['run_prefix']} shard {shard}: paper {pid} twice")
        listed.add(pid)
        if pid in split["test_ids"]:
            continue
        if split["parts"].get(pid) not in contract.PARTS[TASK]:
            raise contract.ContractError(f"paper {pid}: not in the split {split['version']}")
        papers[pid] = r
    log.record("papers", "test part of the split", len(listed), len(papers))
    windows, n_in = {pid: [] for pid in papers}, 0
    for r in rows(WINDOWS_FILE):
        n_in += 1
        if r["paper_id"] not in listed:
            raise contract.ContractError(f"{cell['run_prefix']} shard {shard}: a window of paper {r['paper_id']}, "
                                         f"which is not in its papers")
        if r["paper_id"] in windows:
            windows[r["paper_id"]].append(r)
    log.record("windows", "windows of test-part papers", n_in, sum(len(w) for w in windows.values()))
    return {"papers": papers, "windows": windows, "log": log}
