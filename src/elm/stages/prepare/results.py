"""What Step 0 (prepare) leaves for the later stages in data/prepared/: the papers (papers_9108.csv,
read with ``authorship.papers.load_candidate_papers``), the MC questions (mc_<mode>.jsonl), the "team"
items, their second draw for a sample of papers, the "coauthor" items and the fast-score candidates of plan v3
(mc_team.jsonl, mc_team_b.jsonl, mc_coauthor.jsonl, candidates.jsonl), their build card (team_items_card.json:
the settings, the sha256 of every file and the code's commit) and the co-authors of the first authors
(coauthors.jsonl)."""

from __future__ import annotations

import json
from pathlib import Path

from ...authorship.distractors.coauthors_s2 import SUMMARY_FILE, SUMMARY_KEYS
from ...authorship.papers import PAPER_COLUMNS, PAPERS_FILE, mc_file_name
from ...common.config import prepared_dir
from ...common.files import read_jsonl
from .coauthor_items import COAUTHOR_ITEM_KEYS, MC_COAUTHOR_FILE
from .coauthor_items import KIND as KIND_COAUTHOR
from .items import FELL_BACK_KEY, MC_ITEM_KEYS
from .team_items import (
    CANDIDATE_KEYS, CANDIDATES_FILE, MC_TEAM_B_FILE, MC_TEAM_FILE, N_CANDIDATES, ORDERS, TEAM_B_ITEM_KEYS, TEAM_ITEM_KEYS,
)
from .team_items import KIND as KIND_TEAM
from .team_items import KIND_B as KIND_TEAM_B

N_ORDERS = len(ORDERS)   # the orders every team item is asked in (4; a label needs all of them)
BUILD_CARD_FILE = "team_items_card.json"   # how the plan-v3 item files were built (stages/prepare/pipeline.write_build_card)

# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {
    PAPERS_FILE: tuple(PAPER_COLUMNS),
    mc_file_name("<mode>"): MC_ITEM_KEYS + (FELL_BACK_KEY,),
    MC_TEAM_FILE: TEAM_ITEM_KEYS,
    MC_TEAM_B_FILE: TEAM_B_ITEM_KEYS,
    MC_COAUTHOR_FILE: COAUTHOR_ITEM_KEYS,
    CANDIDATES_FILE: CANDIDATE_KEYS,
    SUMMARY_FILE: SUMMARY_KEYS,
}


def papers_file() -> Path:
    """data/prepared/papers_9108.csv"""
    return prepared_dir() / PAPERS_FILE


def mc_file(mode: str) -> Path:
    """data/prepared/mc_<mode>.jsonl"""
    return prepared_dir() / mc_file_name(mode)


def mc_team_file() -> Path:
    """data/prepared/mc_team.jsonl"""
    return prepared_dir() / MC_TEAM_FILE


def mc_team_b_file() -> Path:
    """data/prepared/mc_team_b.jsonl"""
    return prepared_dir() / MC_TEAM_B_FILE


def mc_coauthor_file() -> Path:
    """data/prepared/mc_coauthor.jsonl"""
    return prepared_dir() / MC_COAUTHOR_FILE


def candidates_file() -> Path:
    """data/prepared/candidates.jsonl"""
    return prepared_dir() / CANDIDATES_FILE


def coauthors_file() -> Path:
    """data/prepared/coauthors.jsonl"""
    return prepared_dir() / SUMMARY_FILE


def build_card_file() -> Path:
    """data/prepared/team_items_card.json"""
    return prepared_dir() / BUILD_CARD_FILE


def load_build_card(folder: str | Path | None = None) -> dict:
    """The build card of the plan-v3 item files in data/prepared/ (or ``folder``): ``{kind: section}`` with
    one section per builder (``team``: mc_team.jsonl, candidates.jsonl, mc_team_b.jsonl; ``coauthor``:
    mc_coauthor.jsonl), each with ``built``, ``limit``, ``settings``, ``inputs``, ``outputs`` (sha256 and
    number of lines per file), ``git_commit`` and ``code_warning``; {} while no card is written."""
    file = Path(folder) / BUILD_CARD_FILE if folder else build_card_file()
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}


def load_mc_team() -> dict[str, dict]:
    """``{paper_id: item}`` from data/prepared/mc_team.jsonl (options in the canonical order, the true
    list first, and the four orders asked); {} while the file is not built."""
    return {it["paper_id"]: it for it in read_jsonl(mc_team_file())}


def load_mc_team_b() -> dict[str, dict]:
    """``{paper_id: item}`` from data/prepared/mc_team_b.jsonl: the second draw of the three false lists
    for the sampled papers only (kind ``team_b``, the same orders and columns as mc_team.jsonl plus
    ``first_draw_sources``); {} while the file is not built."""
    return {it["paper_id"]: it for it in read_jsonl(mc_team_b_file())}


def load_mc_coauthor() -> dict[str, dict]:
    """``{paper_id: item}`` from data/prepared/mc_coauthor.jsonl: the coauthor kind (one position replaced by
    three real co-authors of the first author; the same four orders, the true list first) for the papers that
    can have an item; {} while the file is not built."""
    return {it["paper_id"]: it for it in read_jsonl(mc_coauthor_file())}


def load_candidates() -> dict[str, dict]:
    """``{paper_id: row}`` from data/prepared/candidates.jsonl (the 20 candidate lists of the fast
    score and each true author alone); {} while the file is not built."""
    return {r["paper_id"]: r for r in read_jsonl(candidates_file())}


def load_coauthors() -> dict[str, dict]:
    """``{paper_id: row}`` from data/prepared/coauthors.jsonl (the first author and the co-authors of
    every fetched paper); {} while nothing is fetched."""
    return {r["paper_id"]: r for r in read_jsonl(coauthors_file())}


def load_mc_items(modes: list[str]) -> dict[str, dict[str, dict]]:
    """``{mode: {paper_id: item}}`` from data/prepared/mc_<mode>.jsonl.

    A mode whose file does not exist yet is left out (with a printed note),
    so a run can start before every MC file is built. A file may also cover
    only some papers (collaborator_swap while the fetch is still going); the
    filter stage then asks that mode only for the papers it has.
    """
    out = {}
    for mode in modes:
        file = mc_file(mode)
        if not file.exists():
            print(f"[filter] NOTE: {file.name} does not exist yet -> mode '{mode}' is skipped for now. "
                  "Build it and run the same command again to add it.")
            continue
        out[mode] = {it["paper_id"]: it for it in read_jsonl(file)}
    return out
