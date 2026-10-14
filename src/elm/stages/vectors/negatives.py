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
texts can be rebuilt without the model. A build paper whose pool holds no fitting source gets no text
(skipped and counted); one with fewer than N_FALSE keeps the lists found and its difference averages
over fewer texts (on split v1, 432 of 472 build papers get all three from a build-only pool).

The leakage share (``leakage_share_build_texts`` in run.json): the share of the split's tune and test
papers with an author key (names.author_key, surname + first initial, any field) among the names of any
build text, true or false lists.
"""

from __future__ import annotations

import math
import random
from collections import Counter

from ...authorship.distractors import REAL_TEAM
from ...authorship.distractors.real_team import build, make_pool
from ...authorship.names import author_key, initial_surname, valid_key
from .methods.mc_contrast import false_lists
from .results import BUILD_LIST_KEYS

NEGATIVES = ("build_pool", "measure_items")
BUILD_POOL, MEASURE_ITEMS = NEGATIVES
DEFAULT_NEGATIVES = BUILD_POOL
N_FALSE = 3                        # false lists per build paper, as in its team item (plan v3, section 6.1)


def true_list(paper: dict) -> list[str]:
    """The paper's authors in the shared "initial. surname" format (the true option of its team item)."""
    return [initial_surname(a) for a in paper["authors"]]


def _record(paper_id: str, lists, sources, window, over_cap: int, et_al_mismatch: int) -> dict:
    values = (paper_id, [list(lst) for lst in lists], list(sources), window, int(over_cap), int(et_al_mismatch))
    return dict(zip(BUILD_LIST_KEYS, values))


def draw_from_build_pool(build_papers: list[dict], pool_papers: list[dict], bins: list[str], seed: int) -> list[dict]:
    """One record per build paper, in order (results.BUILD_LIST_KEYS): N_FALSE false lists drawn by the
    real_team rule from ``pool_papers`` (the build part of the split), the paper's own list excluded; the
    reuse cap is counted over the build papers in their order and the tie-breaks are seeded per paper,
    exactly as the team items are built."""
    pool = make_pool(pool_papers, bins)
    used: Counter = Counter()
    out = []
    for paper in build_papers:
        rng = random.Random(f"{seed}-{paper['paper_id']}-{REAL_TEAM}")
        s = build(paper, pool, N_FALSE, rng, used=used, exclude_lists=[true_list(paper)])
        out.append(_record(paper["paper_id"], s.lists, s.sources, s.window, s.over_cap, s.et_al_mismatch))
    return out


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
                  bins: list[str], seed: int) -> list[dict]:
    """The records of build_false_lists.jsonl for the chosen ``negatives`` option."""
    if negatives == BUILD_POOL:
        return draw_from_build_pool(build_papers, pool_papers, bins, seed)
    if negatives == MEASURE_ITEMS:
        return from_measure_items(build_papers, items)
    raise ValueError(f"unknown negatives option {negatives!r}; choose from {NEGATIVES}")


def items_from_records(records: list[dict], papers: list[dict]) -> dict[str, dict]:
    """``{paper_id: item}`` as the methods read it (``options`` = [the true list, *the false lists],
    ``correct_index`` 0) for every record with at least one false list; a build paper without one is left
    out, so the methods skip it."""
    by = {p["paper_id"]: p for p in papers}
    return {r["paper_id"]: {"paper_id": r["paper_id"], "options": [true_list(by[r["paper_id"]]), *r["lists"]],
                            "correct_index": 0}
            for r in records if r["lists"]}


def _keys(names) -> set[str]:
    """The author keys of some names; a name without letters gives no key (``names.valid_key``, as the
    split's blocks do)."""
    return {k for k in map(author_key, names) if valid_key(k)}


def text_keys(items: dict[str, dict]) -> set[str]:
    """The author keys of every name in the build texts: the true and the false lists of every item."""
    return set().union(*(_keys(names) for it in items.values() for names in it["options"])) if items else set()


def leakage_share(items: dict[str, dict], papers: list[dict]) -> float:
    """The share of ``papers`` (the split's tune and test papers) with an author key among the names of
    the build texts (``items``); NaN without papers."""
    if not papers:
        return math.nan
    keys = text_keys(items)
    return sum(bool(_keys(p["authors"]) & keys) for p in papers) / len(papers)
