"""Step 0's multiple-choice items: one JSON record per paper and MC mode.

random_field and same_field_swap are built with the old team's distractor code
(authorship/distractors/), no_title is a copy of random_field with the title
hidden in the question (authorship/questions/mc4_no_title.py), and
collaborator_swap is built from the co-authors fetched from Semantic Scholar.
"""

from __future__ import annotations

from ...authorship.distractors import COLLABORATOR_SWAP, METHODS, RANDOM_FIELD, SAMPLED
from ...authorship.distractors.old_team import distractor_builder
from ...authorship.questions.mc4 import LETTERS4
from ...authorship.questions.mc4_no_title import MODE as NO_TITLE
from ...authorship.questions.mc4_no_title import build_no_title_items
from ...common.config import load_config

# Keys of one line of data/prepared/mc_<mode>.jsonl (collaborator_swap adds FELL_BACK_KEY).
MC_ITEM_KEYS = ("paper_id", "title", "year", "field", "citations", "citation_bin", "true_authors",
                "mode", "options", "correct_index", "correct_label")
FELL_BACK_KEY = "fell_back"


def mc_record(paper: dict, item, mode: str) -> dict:
    """One line of mc_<mode>.jsonl from an item of the old team's DistractorBuilder."""
    return {
        "paper_id": paper["paper_id"],
        "title": paper["title"],
        "year": paper["year"],
        "field": paper["field"],
        "citations": paper["citations"],
        "citation_bin": paper["citation_bin"],
        "true_authors": list(paper["authors"]),
        "mode": mode,
        "options": [list(o) for o in item.options],
        "correct_index": int(item.correct_index),
        "correct_label": LETTERS4[item.correct_index],
    }


def build_mc_items(all_papers: list[dict], chosen: list[dict], modes: list[str],
                   seed: int | None = None) -> dict[str, list[dict]]:
    """Build one MC item per chosen paper for every mode that needs no
    outside data: random_field, same_field_swap and no_title.

    ``collaborator_swap`` is ignored here (see ``build_collaborator_items``).
    Returns ``{mode: [record, ...]}``. Each record has: paper_id, title, year,
    field, citations, citation_bin, true_authors, mode, options (4 author
    lists in A..D order), correct_index (0..3), correct_label (A..D).
    """
    seed = load_config()["seed"] if seed is None else seed
    builder = distractor_builder(all_papers, seed)  # field pools from ALL papers, on purpose

    def sampled(mode: str) -> list[dict]:
        records = []
        for paper in chosen:
            item = SAMPLED[mode].build(builder, paper)
            if item.fell_back:
                raise RuntimeError(f"unexpected fallback for {paper['paper_id']} in mode {mode}")
            records.append(mc_record(paper, item, mode))
        return records

    out: dict[str, list[dict]] = {}
    for mode in modes:
        if mode in SAMPLED:
            out[mode] = sampled(mode)
        elif mode == NO_TITLE:
            base = out.get(RANDOM_FIELD) or sampled(RANDOM_FIELD)   # same seed -> same items
            out[mode] = build_no_title_items(base)
        elif mode == COLLABORATOR_SWAP:
            continue
        else:
            raise ValueError(f"unknown MC mode {mode!r}")
    return out


def build_collaborator_items(all_papers: list[dict], chosen: list[dict],
                             collaborators: dict[str, list[str]],
                             seed: int | None = None) -> list[dict]:
    """``collaborator_swap`` items for the papers whose first author is a key
    of ``collaborators`` (= was fetched). Papers not fetched yet are left out.

    Each wrong option is the true list with one name replaced by a real
    co-author of the first author. With fewer than 3 usable co-authors the old
    team's code falls back to same_field_swap; the record says so in ``fell_back``.
    """
    seed = load_config()["seed"] if seed is None else seed
    builder = distractor_builder(all_papers, seed)
    records = []
    for paper in chosen:
        first = paper["authors"][0] if paper["authors"] else None
        if first not in collaborators:
            continue
        item = METHODS[COLLABORATOR_SWAP].build(builder, paper, collaborators[first])
        rec = mc_record(paper, item, COLLABORATOR_SWAP)
        rec[FELL_BACK_KEY] = bool(item.fell_back)
        records.append(rec)
    return records
