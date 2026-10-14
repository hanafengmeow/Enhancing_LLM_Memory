"""The "team" kind of multiple-choice item (plan v3, section 1.4) and the fast-score candidates (section 5):
mc_team.jsonl and candidates.jsonl in data/prepared/, built from papers_9108.csv with the real_team
distractor. Kept apart from items.py, the old option builders, which stay as the record of the 10/5 run.

One item per paper: the four options in the canonical order [true, false 1, false 2, false 3], every
name "initial. surname" (authorship/names.py), and the four Williams orders in which the question is
asked: the true list sits once in each position and each option follows each other option once.
One candidate row per paper: the true list, the item's three false lists, sixteen more by the same rule
without the reuse cap, and each of the first 8 true authors alone as a one-name list (the order-free
first-name margin; names.scored_names: only the first 8 names of a list are ever scored).
The candidate lists are distinct as lists of names (not only by source paper): a team that another paper
carries too appears once, and sources are drawn until 19 distinct false lists exist or the pool is
exhausted (``n_lists`` records how many there are). The reuse cap of the question's false lists is soft:
at most 3 uses per paper, filled from the least-used sources when the pool runs out, recorded in
``over_cap``. The reuse counter is filled in a seeded random order of the papers (real_team.draw_order),
not in file order, which is sorted by citation bin and would leave the top bins the used-up neighbours;
the output keeps file order. "et al." is a hard constraint: a long true list (more than 8 authors) gets long false lists
and a short one short ones; ``et_al_mismatch`` counts the lists for which the pool could not meet it.

The second draw (kind "team_b", mc_team_b.jsonl; plan v3 section 1.4 (iii)): for a seeded sample of
papers stratified by citation bin (base.yaml -> prepare.second_draw: n_papers, seed; about the same
number per bin), three more false lists by the same rule from the same pool, never one of the first
draw's three sources nor one of its four lists by name, asked in the same four orders. "The same rule"
includes the reuse cap: the second draw continues the first draw's final counter (every first-draw use
counts) in a seeded random order of the sample, so its lists stretch as far in bin as the first draw's
would for papers drawn last, instead of meeting a fresh counter that keeps them in the nearest bins. The label stage
compares the pass label under the two draws: a model that prefers one team for reasons unrelated to the
truth passes both draws with probability about 1/16, so the agreement says how much of the label depends
on which false lists were drawn. ``first_draw_sources`` records the first draw's sources for the check.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

from ...authorship.distractors import REAL_TEAM
from ...authorship.distractors.real_team import N_FALSE, WINDOW_NAMES, WINDOWS, build, draw_order, make_pool
from ...authorship.names import FORMAT, LIST_CAP, initial_surname, scored_names
from ...authorship.papers import load_candidate_papers, mc_file_name
from ...common.config import load_config, prepared_dir
from ...common.files import spaced_indexes, write_jsonl

KIND = "team"
KIND_B = "team_b"                      # the second, independent draw of the false lists (a seeded sample of papers)
MC_TEAM_FILE = mc_file_name(KIND)      # mc_team.jsonl
MC_TEAM_B_FILE = mc_file_name(KIND_B)  # mc_team_b.jsonl
CANDIDATES_FILE = "candidates.jsonl"
# N_FALSE (3, the false lists in the question) is the distractor's (authorship/distractors/real_team.py).
N_CANDIDATES = 19                      # false lists among the candidates; the first N_FALSE are the question's
# The four Williams orders over the canonical options 0 (true), 1, 2, 3: ABDC, BCAD, CDBA, DACB.
# ORDERS[k][i] is the canonical option shown at letter i (A, B, C, D) in order k.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))

# Keys of one line of mc_team.jsonl and of candidates.jsonl (explained in README.md, "Metrics").
TEAM_ITEM_KEYS = ("paper_id", "kind", "options", "correct_index", "false_sources", "orders", "format",
                  "bin_window", "over_cap", "et_al_mismatch")
CANDIDATE_KEYS = ("paper_id", "lists", "sources", "author_first", "format", "n_lists", "bin_window",
                  "et_al_mismatch")
TEAM_B_ITEM_KEYS = (*TEAM_ITEM_KEYS, "first_draw_sources")   # mc_team_b.jsonl: the same, plus the first draw's sources


def build_team_items(all_papers: list[dict], chosen: list[dict], bins: list[str],
                     seed: int) -> tuple[list[dict], list[dict], list[str]]:
    """One item and one candidate row per chosen paper; the pool of sources is ``all_papers``.

    Returns (items, candidates, skipped), each in the order of ``chosen``: ``skipped`` holds the papers
    whose field and list size give fewer than N_FALSE sources even in any bin; they get no item and no
    candidates. The reuse cap is counted over the chosen papers in a seeded random order
    (``real_team.draw_order(chosen, seed)``), so no citation bin is drawn last; the random tie-breaks
    are seeded per paper. The extra candidates exclude the question's sources by id and the question's
    four lists by name.
    """
    pool = make_pool(all_papers, bins)
    used: Counter = Counter()
    built: dict[str, tuple[dict, dict] | None] = {}
    for paper in draw_order(chosen, seed):
        rng = random.Random(f"{seed}-{paper['paper_id']}-{REAL_TEAM}")
        question = build(paper, pool, N_FALSE, rng, used=used)
        if len(question.lists) < N_FALSE:
            built[paper["paper_id"]] = None
            continue
        true = [initial_surname(a) for a in paper["authors"]]
        extra = build(paper, pool, N_CANDIDATES - N_FALSE, rng, exclude=set(question.sources),
                      exclude_lists=[true, *question.lists])
        item = {
            "paper_id": paper["paper_id"], "kind": KIND, "options": [true, *question.lists],
            "correct_index": 0, "false_sources": question.sources, "orders": [list(o) for o in ORDERS],
            "format": FORMAT, "bin_window": question.window, "over_cap": question.over_cap,
            "et_al_mismatch": question.et_al_mismatch,
        }
        lists = [true, *question.lists, *extra.lists]
        assert len({tuple(lst) for lst in lists}) == len(lists), f"{paper['paper_id']}: candidate lists repeat"
        built[paper["paper_id"]] = (item, {
            "paper_id": paper["paper_id"], "lists": lists,
            "sources": [paper["paper_id"], *question.sources, *extra.sources],
            "author_first": [[a] for a in scored_names(true)], "format": FORMAT, "n_lists": len(lists),
            "bin_window": extra.window, "et_al_mismatch": question.et_al_mismatch + extra.et_al_mismatch,
        })
    items, candidates, skipped = [], [], []
    for paper in chosen:                                    # back to the order of ``chosen`` (file order)
        row = built[paper["paper_id"]]
        if row is None:
            skipped.append(paper["paper_id"])
        else:
            items.append(row[0])
            candidates.append(row[1])
    return items, candidates, skipped


# ── the second draw (kind team_b) ────────────────────────────────────────────

def second_draw_sample(papers: list[dict], bins: list[str], n_papers: int, seed: int) -> list[dict]:
    """``n_papers`` of ``papers`` (those with a team item), stratified by citation bin: n_papers // bins
    per bin, the remainder one more in the first bins (bin order); a bin with fewer papers gives all of
    them. Inside a bin the papers keep file order and ``random.Random(seed)`` samples them, bin by bin,
    so the same seed always gives the same sample. The result is in bin order, file order inside."""
    by_bin: dict[str, list[dict]] = {b: [] for b in bins}
    for p in papers:
        by_bin.setdefault(p["citation_bin"], []).append(p)
    base, extra = divmod(int(n_papers), len(bins))
    rnd = random.Random(seed)
    sample = []
    for i, b in enumerate(bins):
        pool = by_bin[b]
        k = min(base + (1 if i < extra else 0), len(pool))
        picked = set(rnd.sample(range(len(pool)), k))
        sample += [p for j, p in enumerate(pool) if j in picked]
    return sample


def build_team_b_items(all_papers: list[dict], sample: list[dict], first_draw: dict[str, dict], bins: list[str],
                       seed: int) -> tuple[list[dict], list[str]]:
    """One team_b item per paper of ``sample``: three false lists by the same rule as the first draw
    (``real_team.build``; tie-breaks seeded per paper with ``seed``), never one of the first draw's three
    sources (``first_draw``: the team items by paper id, all of them) nor one of its four lists by name.
    The reuse counter continues the first draw's final one (each first-draw source counted once per use,
    exactly the counter the first draw ended with) and is updated over the sample in a seeded random
    order (``real_team.draw_order(sample, seed)``). Returns (items, skipped) in the order of ``sample``:
    a paper left with fewer than N_FALSE sources gets no item."""
    pool = make_pool(all_papers, bins)
    used: Counter = Counter(s for it in first_draw.values() for s in it["false_sources"])
    built: dict[str, dict | None] = {}
    for paper in draw_order(sample, seed):
        first = first_draw[paper["paper_id"]]
        rng = random.Random(f"{seed}-{paper['paper_id']}-{REAL_TEAM}-{KIND_B}")
        question = build(paper, pool, N_FALSE, rng, used=used, exclude=set(first["false_sources"]),
                         exclude_lists=first["options"])
        if len(question.lists) < N_FALSE:
            built[paper["paper_id"]] = None
            continue
        assert not set(question.sources) & set(first["false_sources"]), f"{paper['paper_id']}: a source repeats"
        built[paper["paper_id"]] = {
            "paper_id": paper["paper_id"], "kind": KIND_B, "options": [first["options"][0], *question.lists],
            "correct_index": 0, "false_sources": question.sources, "orders": [list(o) for o in ORDERS],
            "format": FORMAT, "bin_window": question.window, "over_cap": question.over_cap,
            "et_al_mismatch": question.et_al_mismatch, "first_draw_sources": list(first["false_sources"]),
        }
    items = [built[p["paper_id"]] for p in sample if built[p["paper_id"]] is not None]
    return items, [p["paper_id"] for p in sample if built[p["paper_id"]] is None]


def write_team_items(limit: int | None = None, out_dir: str | Path | None = None) -> list[Path]:
    """Build and write mc_team.jsonl and candidates.jsonl (data/prepared/, or ``out_dir``) for every
    paper of papers_9108.csv, or for ``limit`` papers evenly spaced through it, and mc_team_b.jsonl for
    the second draw's sample of them (base.yaml -> prepare.second_draw; left out without that key);
    prints a report."""
    cfg = load_config()
    bins, seed = cfg["prepare"]["bins"], int(cfg["seed"])
    papers = load_candidate_papers()
    chosen = [papers[i] for i in spaced_indexes(len(papers), limit)]
    items, candidates, skipped = build_team_items(papers, chosen, bins, seed)
    out_dir = Path(out_dir) if out_dir else prepared_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [write_jsonl(out_dir / MC_TEAM_FILE, items), write_jsonl(out_dir / CANDIDATES_FILE, candidates)]
    print_report(items, candidates, skipped, len(chosen))
    second = cfg["prepare"].get("second_draw")
    if second:
        first_draw = {it["paper_id"]: it for it in items}
        sample = second_draw_sample([p for p in chosen if p["paper_id"] in first_draw], bins,
                                    int(second["n_papers"]), int(second["seed"]))
        items_b, skipped_b = build_team_b_items(papers, sample, first_draw, bins, int(second["seed"]))
        written.append(write_jsonl(out_dir / MC_TEAM_B_FILE, items_b))
        print_report_b(items_b, skipped_b, sample, bins, second)
    print("written:")
    for p in written:
        print(f"  {p}")
    return written


def print_report_b(items: list[dict], skipped: list[str], sample: list[dict], bins: list[str], second: dict) -> None:
    """The second draw: the sample per bin, the items, how far the bins had to widen, the cap overruns."""
    per_bin = Counter(p["citation_bin"] for p in sample)
    print(f"second draw (kind {KIND_B}; n_papers {second['n_papers']}, seed {second['seed']}): sample {len(sample)} papers "
          f"({', '.join(f'{b}: {per_bin[b]}' for b in bins)}) | items: {len(items)} | without {N_FALSE} new false lists "
          f"(left out): {len(skipped)}")
    by_window = Counter(it["bin_window"] for it in items)
    print("  its false lists found in: " + ", ".join(f"{WINDOW_NAMES[w]}: {by_window[w]}" for w in WINDOWS))
    over = [it for it in items if it["over_cap"]]
    print(f"  items with a false list from a source over the reuse cap: {len(over)} ({sum(it['over_cap'] for it in over)} lists); "
          f"\"et al.\" not uniform: {sum(1 for it in items if it['et_al_mismatch'])}")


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
