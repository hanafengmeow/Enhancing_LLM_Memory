"""Where the false lists of the build texts come from (plan v3, section 6.1; user, 2026-10-14), and the
leakage they cause. The option ``negatives`` of the vectors config:

  build_pool     (the default) every build paper's false lists are drawn again by the real_team rule
                 (same field, same list size, the same side of the "et al." cap, the citation bin widened
                 only when needed, the closest year, no shared author key, the soft reuse cap, never the
                 paper's own list) from a pool that holds ONLY the papers of the split's build part, so no
                 tune or test paper's team enters a build text
  measure_items  the three false lists of the paper's team item (mc_team.jsonl, whose pool is every
                 paper): the lists the measure run showed; the teams of tune and test papers leak into
                 the build texts (the behaviour before 2026-10-14)

The tune papers' states (the separation check) always use the measure items' lists: they build no
vector. Either way, build_false_lists.jsonl records every build paper's lists and their sources, so the
texts can be rebuilt without the model.

A build-only pool can run dry (on split v1, 432 of 472 build papers get all three lists from it; on a
small split most do not). With ``build_pool`` a build paper that gets fewer than N_FALSE lists from the
build pool takes the missing ones from a second pool, the split's build + tune papers of every group
(the dev papers; NEVER a test paper), with the lists already found excluded, the same reuse counter and
the same per-paper rng; its record says ``pool_fallback: "dev"``. A paper with no fitting source in
either pool gets no text (skipped and counted); one with fewer than N_FALSE keeps the lists found and
its difference averages over fewer texts.

The leakage share (``leakage_share_build_texts`` in run.json): the share of the split's tune and test
papers with an author key (names.author_keys, surname + first initial of the shown form, any field) among
the names of any build text, true or false lists.

The bin distance (``false_list_bin_distance`` in run.json; user, 2026-10-14, audit STE-F7): per build paper,
how many citation bins each false list's source paper lies from the paper's own bin, and the count of
false lists per distance over all build papers. The build pool holds only recognised papers and is small,
so the rule may reach into more cited bins than the paper's own (fame entering the contrast); the rule is
revisited only if these distances turn out large. The option is chosen by base.yaml ``vectors.negatives``
(an experiment's ``grid.negatives`` overrides it).
"""

from __future__ import annotations

import math
import random
from collections import Counter

from ...authorship.distractors.real_team import N_FALSE, build, draw_all, make_pool
from ...authorship.names import author_keys, initial_surnames
from .methods.mc_contrast import false_lists
from .results import BUILD_LIST_KEYS

NEGATIVES = ("build_pool", "measure_items")
BUILD_POOL, MEASURE_ITEMS = NEGATIVES
# N_FALSE (3 false lists per build paper, as in its team item; plan v3, section 6.1) is the distractor's.
DEV_POOL = "dev"                   # the pool_fallback value of a record with a list from the build + tune pool


def true_list(paper: dict) -> list[str]:
    """The paper's authors in the shared "initial. surname" format (``names.initial_surnames``: the true
    option of its team item)."""
    return initial_surnames(paper["authors"])


def _record(paper_id: str, lists, sources, window, over_cap: int, et_al_mismatch: int, pool_fallback: str | None = None) -> dict:
    values = (paper_id, [list(lst) for lst in lists], list(sources), window, int(over_cap), int(et_al_mismatch), pool_fallback)
    return dict(zip(BUILD_LIST_KEYS, values))


def draw_from_build_pool(build_papers: list[dict], pool_papers: list[dict], bins: list[str], seed: int,
                         dev_papers: list[dict] | None = None) -> list[dict]:
    """One record per build paper, in order (results.BUILD_LIST_KEYS): N_FALSE false lists drawn by the
    real_team rule from ``pool_papers`` (the build part of the split), the paper's own list excluded; the
    reuse cap is counted over the build papers in a seeded order independent of the input order, so no
    citation bin draws last, and the tie-breaks are seeded per paper (``real_team.draw_all``, exactly as
    the team items are built); the records come back in the build papers' order. With ``dev_papers`` (the
    split's build + tune papers), a paper that got fewer than N_FALSE lists draws the rest from them (the
    sources and lists already found excluded, the same counter and rng); ``bin_window`` is the build draw's
    when it found a list, else the dev draw's; ``over_cap`` and ``et_al_mismatch`` add up over both draws."""
    pool = make_pool(pool_papers, bins)
    dev = make_pool(dev_papers, bins) if dev_papers is not None else None
    used: Counter = Counter()

    def draw(paper: dict, rng: random.Random) -> dict:
        true = true_list(paper)
        s = build(paper, pool, N_FALSE, rng, used=used, exclude_lists=[true])
        lists, sources, window, over_cap, et_al = list(s.lists), list(s.sources), s.window, s.over_cap, s.et_al_mismatch
        fallback = None
        if len(lists) < N_FALSE and dev is not None:
            d = build(paper, dev, N_FALSE - len(lists), rng, used=used, exclude=set(sources), exclude_lists=[true, *lists])
            if d.lists:
                fallback, window = DEV_POOL, (window if lists else d.window)
                lists, sources = lists + d.lists, sources + d.sources
                over_cap, et_al = over_cap + d.over_cap, et_al + d.et_al_mismatch
        return _record(paper["paper_id"], lists, sources, window, over_cap, et_al, fallback)

    return draw_all(build_papers, seed, draw)


def from_measure_items(build_papers: list[dict], items: dict[str, dict]) -> list[dict]:
    """One record per build paper that has a team item: the item's false lists and their sources."""
    out = []
    for paper in build_papers:
        it = items.get(paper["paper_id"])
        if it:
            out.append(_record(paper["paper_id"], false_lists(it), it["false_sources"], it["bin_window"],
                               it["over_cap"], it["et_al_mismatch"]))
    return out


def build_records(negatives: str, build_papers: list[dict], pool_papers: list[dict], items: dict[str, dict],
                  bins: list[str], seed: int, dev_papers: list[dict] | None = None) -> list[dict]:
    """The records of build_false_lists.jsonl for the chosen ``negatives`` option; ``dev_papers`` (the
    fallback pool) matter for build_pool only."""
    if negatives == BUILD_POOL:
        return draw_from_build_pool(build_papers, pool_papers, bins, seed, dev_papers=dev_papers)
    if negatives == MEASURE_ITEMS:
        return from_measure_items(build_papers, items)
    raise ValueError(f"unknown negatives option {negatives!r}; choose from {NEGATIVES}")


def lists_per_paper(records: list[dict]) -> dict[str, int]:
    """``{"0": a, "1": b, "2": c, "3": d}``: how many build papers have that many false lists (string
    keys, as run.json stores them)."""
    counts = Counter(len(r["lists"]) for r in records)
    return {str(k): int(counts.get(k, 0)) for k in range(N_FALSE + 1)}


def n_from_dev_pool(records: list[dict]) -> int:
    """How many build papers have a list from the build + tune pool (``pool_fallback`` = "dev")."""
    return sum(1 for r in records if r.get("pool_fallback") == DEV_POOL)


def items_from_records(records: list[dict], papers: list[dict]) -> dict[str, dict]:
    """``{paper_id: item}`` as the methods read it (``options`` = [the true list, *the false lists],
    ``correct_index`` 0) for every record with at least one false list; a build paper without one is left
    out, so the methods skip it."""
    by = {p["paper_id"]: p for p in papers}
    return {r["paper_id"]: {"paper_id": r["paper_id"], "options": [true_list(by[r["paper_id"]]), *r["lists"]],
                            "correct_index": 0}
            for r in records if r["lists"]}


def text_keys(items: dict[str, dict]) -> set[str]:
    """The author keys (``names.author_keys``) of every name in the build texts: the true and the false
    lists of every item."""
    return set().union(*(author_keys(names) for it in items.values() for names in it["options"])) if items else set()


def leakage_share(items: dict[str, dict], papers: list[dict]) -> float:
    """The share of ``papers`` (the split's tune and test papers) with an author key among the names of
    the build texts (``items``); NaN without papers."""
    if not papers:
        return math.nan
    keys = text_keys(items)
    return sum(bool(author_keys(p["authors"]) & keys) for p in papers) / len(papers)


def bin_distances(records: list[dict], papers: list[dict], bins: list[str]) -> dict[str, list[int | None]]:
    """``{build paper: [distance of each false list]}``: how many citation bins the source paper of each of
    its false lists lies from the paper's own bin (the difference of their places in ``bins``, base.yaml
    prepare.bins, the order the real_team rule widens in; None when a bin is unknown). ``papers``: every
    paper a source may be (the candidate papers). Example: a paper in bin 33-64 whose lists come from papers
    in 33-64, 65-128 and 9-16 gets [0, 1, 2]."""
    index = {b: i for i, b in enumerate(bins)}
    place = {p["paper_id"]: index.get(p.get("citation_bin")) for p in papers}

    def distance(a: str, b: str) -> int | None:
        return None if place.get(a) is None or place.get(b) is None else abs(place[a] - place[b])
    return {r["paper_id"]: [distance(s, r["paper_id"]) for s in r["sources"]] for r in records}


def bin_distance_summary(distances: dict[str, list[int | None]]) -> dict:
    """What run.json records (``false_list_bin_distance``): ``per_paper`` (``bin_distances``), ``counts``
    (``{"0": n, "1": n, ...}``: false lists per distance over every build paper), ``mean`` and ``max`` (None
    without a list) and ``n_unknown`` (lists whose distance is unknown)."""
    known = [d for ds in distances.values() for d in ds if d is not None]
    counts = Counter(known)
    return {"per_paper": {pid: list(ds) for pid, ds in distances.items()},
            "counts": {str(k): int(counts[k]) for k in sorted(counts)},
            "mean": sum(known) / len(known) if known else None, "max": max(known) if known else None,
            "n_unknown": sum(d is None for ds in distances.values() for d in ds)}
