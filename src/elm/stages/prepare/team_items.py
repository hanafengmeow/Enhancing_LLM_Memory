"""The "team" kind of multiple-choice item (plan v3, section 1.4) and the fast-score candidates (section 5):
mc_team.jsonl and candidates.jsonl in data/prepared/, built from papers_9108.csv with the real_team
distractor. Kept apart from items.py, the old option builders, which stay as the record of the 10/5 run.

One item per paper: the four options in the canonical order [true, false 1, false 2, false 3], every
name "initial. surname" (authorship/names.py), and the four Williams orders in which the question is
asked: the true list sits once in each position and each option follows each other option once.
One candidate row per paper: the true list, the item's three false lists, sixteen more by the same rule
without the reuse cap, and each true author alone as a one-name list (the order-free first-name margin).
The candidate lists are distinct as lists of names (not only by source paper): a team that another paper
carries too appears once, and sources are drawn until 19 distinct false lists exist or the pool is
exhausted (``n_lists`` records how many there are). The reuse cap of the question's false lists is soft:
at most 3 uses per paper, filled from the least-used sources when the pool runs out, recorded in
``over_cap``. "et al." is a hard constraint: a long true list (more than 8 authors) gets long false lists
and a short one short ones; ``et_al_mismatch`` counts the lists for which the pool could not meet it.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

from ...authorship.distractors import REAL_TEAM
from ...authorship.distractors.real_team import WINDOW_NAMES, WINDOWS, build, make_pool
from ...authorship.names import FORMAT, LIST_CAP, initial_surname
from ...authorship.papers import load_candidate_papers, mc_file_name
from ...common.config import load_config, prepared_dir
from ...common.files import spaced_indexes, write_jsonl

KIND = "team"
MC_TEAM_FILE = mc_file_name(KIND)      # mc_team.jsonl
CANDIDATES_FILE = "candidates.jsonl"
N_FALSE = 3                            # false lists in the question
N_CANDIDATES = 19                      # false lists among the candidates; the first N_FALSE are the question's
# The four Williams orders over the canonical options 0 (true), 1, 2, 3: ABDC, BCAD, CDBA, DACB.
# ORDERS[k][i] is the canonical option shown at letter i (A, B, C, D) in order k.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))

# Keys of one line of mc_team.jsonl and of candidates.jsonl (explained in README.md, "Metrics").
TEAM_ITEM_KEYS = ("paper_id", "kind", "options", "correct_index", "false_sources", "orders", "format",
                  "bin_window", "over_cap", "et_al_mismatch")
CANDIDATE_KEYS = ("paper_id", "lists", "sources", "author_first", "format", "n_lists", "bin_window",
                  "et_al_mismatch")


def build_team_items(all_papers: list[dict], chosen: list[dict], bins: list[str],
                     seed: int) -> tuple[list[dict], list[dict], list[str]]:
    """One item and one candidate row per chosen paper; the pool of sources is ``all_papers``.

    Returns (items, candidates, skipped): ``skipped`` holds the papers whose field and list size give
    fewer than N_FALSE sources even in any bin; they get no item and no candidates. The reuse cap is
    counted over the chosen papers in their order (file order), the random tie-breaks are seeded per paper.
    The extra candidates exclude the question's sources by id and the question's four lists by name.
    """
    pool = make_pool(all_papers, bins)
    used: Counter = Counter()
    items, candidates, skipped = [], [], []
    for paper in chosen:
        rng = random.Random(f"{seed}-{paper['paper_id']}-{REAL_TEAM}")
        question = build(paper, pool, N_FALSE, rng, used=used)
        if len(question.lists) < N_FALSE:
            skipped.append(paper["paper_id"])
            continue
        true = [initial_surname(a) for a in paper["authors"]]
        extra = build(paper, pool, N_CANDIDATES - N_FALSE, rng, exclude=set(question.sources),
                      exclude_lists=[true, *question.lists])
        items.append({
            "paper_id": paper["paper_id"], "kind": KIND, "options": [true, *question.lists],
            "correct_index": 0, "false_sources": question.sources, "orders": [list(o) for o in ORDERS],
            "format": FORMAT, "bin_window": question.window, "over_cap": question.over_cap,
            "et_al_mismatch": question.et_al_mismatch,
        })
        lists = [true, *question.lists, *extra.lists]
        assert len({tuple(lst) for lst in lists}) == len(lists), f"{paper['paper_id']}: candidate lists repeat"
        candidates.append({
            "paper_id": paper["paper_id"], "lists": lists,
            "sources": [paper["paper_id"], *question.sources, *extra.sources],
            "author_first": [[a] for a in true], "format": FORMAT, "n_lists": len(lists),
            "bin_window": extra.window, "et_al_mismatch": question.et_al_mismatch + extra.et_al_mismatch,
        })
    return items, candidates, skipped


def write_team_items(limit: int | None = None, out_dir: str | Path | None = None) -> list[Path]:
    """Build and write mc_team.jsonl and candidates.jsonl (data/prepared/, or ``out_dir``) for every
    paper of papers_9108.csv, or for ``limit`` papers evenly spaced through it; prints a report."""
    cfg = load_config()
    papers = load_candidate_papers()
    chosen = [papers[i] for i in spaced_indexes(len(papers), limit)]
    items, candidates, skipped = build_team_items(papers, chosen, cfg["prepare"]["bins"], int(cfg["seed"]))
    out_dir = Path(out_dir) if out_dir else prepared_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [write_jsonl(out_dir / MC_TEAM_FILE, items), write_jsonl(out_dir / CANDIDATES_FILE, candidates)]
    print_report(items, candidates, skipped, len(chosen))
    print("written:")
    for p in written:
        print(f"  {p}")
    return written


def print_report(items: list[dict], candidates: list[dict], skipped: list[str], n_chosen: int) -> None:
    """How far the bins had to widen, the cap overruns, the "et al." mismatches, the short candidate rows, one example."""
    print(f"papers: {n_chosen} | items: {len(items)} | without {N_FALSE} false lists (left out): {len(skipped)}")
    by_window = Counter(it["bin_window"] for it in items)
    print("the question's false lists found in: " + ", ".join(f"{WINDOW_NAMES[w]}: {by_window[w]}" for w in WINDOWS))
    over = [it for it in items if it["over_cap"]]
    print(f"items with a false list from a source over the reuse cap: {len(over)} "
          f"({sum(it['over_cap'] for it in over)} lists)")
    mismatch = [it for it in items if it["et_al_mismatch"]]
    print(f"items with a false list on the other side of the {LIST_CAP}-name cap (\"et al.\" not uniform): "
          f"{len(mismatch)} ({sum(it['et_al_mismatch'] for it in mismatch)} lists); candidate rows: "
          f"{sum(1 for c in candidates if c['et_al_mismatch'])}")
    by_window = Counter(c["bin_window"] for c in candidates)
    print("the extra candidates found in: " + ", ".join(f"{WINDOW_NAMES[w]}: {by_window[w]}" for w in WINDOWS)
          + f", none: {by_window[None]}")
    short = Counter(c["n_lists"] for c in candidates if c["n_lists"] < 1 + N_CANDIDATES)
    print(f"candidate rows with fewer than {1 + N_CANDIDATES} lists: {sum(short.values())} "
          f"{dict(sorted(short.items()))}")
    if items:
        ex = items[0]
        print(f"example {ex['paper_id']} (order 0 = ABDC):")
        for letter, index in zip("ABCD", ex["orders"][0]):
            mark = " <-- true" if index == ex["correct_index"] else ""
            print(f"    {letter}: {'; '.join(ex['options'][index])}{mark}")
