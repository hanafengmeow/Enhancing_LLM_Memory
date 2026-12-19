"""Stratification masks and bootstrap clustering blocks for Paper and PopQA."""

from __future__ import annotations

from collections import Counter

from format_changing.common.examples import FEWSHOT_IDS
from format_changing.common.inputs import is_surface_author_question
from format_changing.evaluate.scoring import is_question_echo, is_short_alias

PAPER_COHORTS = (
    "all_9108",
    "non_example_9105",
    "minyan_test_6374",
    "split_v3_test_3829",
    "split_v3_test_3828_no_fewshot",
    "both_test_2683",
    "citations_le_32",
)
CITATION_BINS = (
    "0-2", "3-4", "5-8", "9-16", "17-32", "33-64", "65-128",
    "129-256", "257-512", "513-1024", "1025-2048", "2049-4096", "4097+",
)
LONG_TAIL_BINS = frozenset(("0-2", "3-4", "5-8", "9-16", "17-32"))
PAPER_GROUPS = ("recalled", "known", "notsure", "unknown")
PAPER_PARTS = ("build", "tune", "test")

POPQA_COHORTS = ("all", "surface_author", "s_pop<100")
POPQA_SPOP_BANDS = ("0-9", "10-99", "100-999", "1000-9999", "10000-99999", ">=100000")


def paper_cohort_masks(papers: list[dict]) -> dict[str, list[bool]]:
    """Return boolean masks for all seven Paper evaluation cohorts."""
    return {
        "all_9108": [True] * len(papers),
        "non_example_9105": [p["paper_id"] not in FEWSHOT_IDS for p in papers],
        "minyan_test_6374": [p["minyan_split"] == "test" for p in papers],
        "split_v3_test_3829": [p["part"] == "test" for p in papers],
        "split_v3_test_3828_no_fewshot": [
            p["part"] == "test" and p["paper_id"] not in FEWSHOT_IDS for p in papers
        ],
        "both_test_2683": [p["minyan_split"] == "test" and p["part"] == "test" for p in papers],
        "citations_le_32": [p["citation_bin"] in LONG_TAIL_BINS for p in papers],
    }


def paper_strata_masks(papers: list[dict]) -> list[tuple[str, str, list[bool]]]:
    """Return (stratum_group, stratum_value, mask) entries for all Paper strata."""
    entries: list[tuple[str, str, list[bool]]] = []
    for name, mask in paper_cohort_masks(papers).items():
        entries.append(("cohort", name, mask))
    for cbin in CITATION_BINS:
        entries.append(("citation_bin", cbin, [p["citation_bin"] == cbin for p in papers]))
    entries.append(("tail_band", "<=32", [p["citation_bin"] in LONG_TAIL_BINS for p in papers]))
    entries.append(("tail_band", ">32", [p["citation_bin"] not in LONG_TAIL_BINS for p in papers]))
    for group in PAPER_GROUPS:
        entries.append(("group", group, [p["group"] == group for p in papers]))
    for part in PAPER_PARTS:
        entries.append(("part", part, [p["part"] == part for p in papers]))
    return entries


def paper_blocks(papers: list[dict]) -> list[str]:
    """Return author-disjoint block_id strings for Paper block-bootstrap resampling."""
    return [str(p["block_id"]) for p in papers]


def spop_band(s_pop: int) -> str:
    """Map a PopQA non-negative subject popularity count to its reporting band."""
    if s_pop < 0:
        raise ValueError(f"s_pop must be non-negative (got {s_pop})")
    if s_pop < 10:
        return "0-9"
    if s_pop < 100:
        return "10-99"
    if s_pop < 1000:
        return "100-999"
    if s_pop < 10000:
        return "1000-9999"
    if s_pop < 100000:
        return "10000-99999"
    return ">=100000"


def popqa_blocks(rows: list[dict]) -> list[int]:
    """Union-find connected components joining rows that share subject_key or question."""
    parent = list(range(len(rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict[tuple[str, str], int] = {}
    for i, r in enumerate(rows):
        for key in (("s", r["subject_key"]), ("q", r["question"])):
            j = first.setdefault(key, i)
            parent[find(i)] = find(j)
    return [find(i) for i in range(len(rows))]


def popqa_cohort_masks(rows: list[dict]) -> dict[str, list[bool]]:
    """Return boolean masks for all three symmetric PopQA headline cohorts."""
    return {
        "all": [True] * len(rows),
        "surface_author": [is_surface_author_question(r["question"]) for r in rows],
        "s_pop<100": [r["s_pop"] < 100 for r in rows],
    }


def popqa_strata_masks(rows: list[dict]) -> list[tuple[str, str, list[bool]]]:
    """Return (stratum_group, stratum_value, mask) entries for all PopQA strata."""
    is_author = [is_surface_author_question(r["question"]) for r in rows]
    q_counts = Counter(r["question"] for r in rows)
    bands = [spop_band(r["s_pop"]) for r in rows]

    entries: list[tuple[str, str, list[bool]]] = [
        ("subset", "all", [True] * len(rows)),
        ("subset", "surface_author", is_author),
        ("subset", "non_author", [not flag for flag in is_author]),
    ]
    for prop in sorted({r["prop"] for r in rows}):
        entries.append(("relation", prop, [r["prop"] == prop for r in rows]))
    for band in POPQA_SPOP_BANDS:
        entries.append(("s_pop_band", band, [b == band for b in bands]))
    entries.append(("long_tail", "s_pop<100", [r["s_pop"] < 100 for r in rows]))
    entries.append(("long_tail", "s_pop<30", [r["s_pop"] < 30 for r in rows]))
    entries.append(("text_uniqueness", "unique_text", [q_counts[r["question"]] == 1 for r in rows]))
    entries.append(("text_uniqueness", "repeated_text", [q_counts[r["question"]] > 1 for r in rows]))
    entries.append((
        "quality",
        "short_alias_excluded",
        [not is_short_alias(r["possible_answers"]) for r in rows],
    ))
    entries.append((
        "quality",
        "question_echo",
        [is_question_echo(r["question"], r["possible_answers"]) for r in rows],
    ))
    return entries
