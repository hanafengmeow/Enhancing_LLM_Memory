"""The "coauthor" kind of multiple-choice item (plan v3, section 1.4): mc_coauthor.jsonl in data/prepared/,
built from papers_9108.csv and coauthors.jsonl with the coauthor distractor (authorship/distractors/coauthor.py:
the true list with one position, the same in all three wrong options, replaced by three real co-authors of the
first author). Asked in the same four orders as the team kind (team_items.ORDERS), with the true list at index
0 of ``options``. A paper without a co-author list, with a single author, or with fewer than three co-authors
who can stand in gets no item; the report counts each reason.

The label stage reads the answers as a refinement of the team kind: a target paper that also passes the
coauthor kind is marked ``knows_full_list`` (the model tells the true list from lists that differ in one real
colleague of the first author). Missing items leave that mark empty; they never change a paper's group.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from ...authorship.distractors import COAUTHOR
from ...authorship.distractors.coauthor import build
from ...authorship.names import FORMAT
from ...authorship.papers import load_candidate_papers, mc_file_name
from ...common.config import load_config, prepared_dir
from ...common.files import spaced_indexes, write_jsonl
from .team_items import ORDERS

KIND = COAUTHOR                           # "coauthor"
MC_COAUTHOR_FILE = mc_file_name(KIND)     # mc_coauthor.jsonl
# Keys of one line of mc_coauthor.jsonl (explained in README.md, "Metrics").
COAUTHOR_ITEM_KEYS = ("paper_id", "kind", "options", "correct_index", "orders", "format", "swap_position",
                      "swapped_out", "swapped_in", "swapped_in_ids", "swapped_in_shared_papers", "n_stand_ins")


def build_coauthor_items(papers: list[dict], coauthors: dict[str, dict], seed: int) -> tuple[list[dict], Counter]:
    """One item per paper that can have one, in the papers' order, and the count of each reason for the rest."""
    items, skipped = [], Counter()
    for p in papers:
        row = coauthors.get(p["paper_id"])
        fields, reason = build(p["paper_id"], p["authors"], (row or {}).get("coauthors") if row and row.get("first_author_id") else None, seed)
        if fields is None:
            skipped[reason] += 1
            continue
        items.append({"paper_id": p["paper_id"], "kind": KIND, "options": fields["options"], "correct_index": 0,
                      "orders": [list(o) for o in ORDERS], "format": FORMAT,
                      **{k: fields[k] for k in COAUTHOR_ITEM_KEYS[6:]}})
    return items, skipped


def write_coauthor_items(limit: int | None = None, out_dir: str | Path | None = None) -> Path:
    """Build and write mc_coauthor.jsonl (data/prepared/, or ``out_dir``) for every paper of papers_9108.csv,
    or for ``limit`` papers evenly spaced through it; prints a report. Needs data/prepared/coauthors.jsonl
    (in git as coauthors.jsonl.gz: ``gunzip -k`` it first)."""
    from .results import coauthors_file, load_coauthors   # results.py imports this module's names
    if not coauthors_file().exists():
        raise FileNotFoundError(f"{coauthors_file()} is missing: unpack it first (gunzip -k {coauthors_file()}.gz)")
    cfg = load_config()
    papers = load_candidate_papers()
    chosen = [papers[i] for i in spaced_indexes(len(papers), limit)]
    items, skipped = build_coauthor_items(chosen, load_coauthors(), int(cfg["seed"]))
    out_dir = Path(out_dir) if out_dir else prepared_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = write_jsonl(out_dir / MC_COAUTHOR_FILE, items)
    print_report(items, skipped, chosen)
    print(f"written:\n  {path}")
    return path


def print_report(items: list[dict], skipped: Counter, chosen: list[dict]) -> None:
    """Items per citation bin, the reasons for the papers without one, the positions and the stand-in pools."""
    have = {it["paper_id"] for it in items}
    by_bin = Counter(p["citation_bin"] for p in chosen)
    with_item = Counter(p["citation_bin"] for p in chosen if p["paper_id"] in have)
    print(f"papers: {len(chosen)} | items: {len(items)} | without an item: {sum(skipped.values())} "
          + "(" + ", ".join(f"{r}: {n}" for r, n in skipped.most_common()) + ")")
    print("items per citation bin: " + ", ".join(f"{b} {with_item[b]}/{n}" for b, n in by_bin.items()))
    pos = Counter(min(it["swap_position"], 5) for it in items)
    print("swap position (5 = 5 or later): " + ", ".join(f"{k}: {pos[k]}" for k in sorted(pos)))
    pools = sorted(it["n_stand_ins"] for it in items)
    if pools:
        print(f"co-authors that could stand in, per item: median {pools[len(pools) // 2]}, fewest {pools[0]}")
    if items:
        ex = items[0]
        print(f"example {ex['paper_id']} (position {ex['swap_position']}: {ex['swapped_out']} -> {', '.join(ex['swapped_in'])}):")
        for i, o in enumerate(ex["options"]):
            print(f"    {'true ' if i == 0 else 'false'}: {'; '.join(o[:8])}{' et al.' if len(o) > 8 else ''}")
