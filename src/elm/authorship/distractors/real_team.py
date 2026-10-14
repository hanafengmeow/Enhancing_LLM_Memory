"""real_team: the wrong options are the author lists of real other papers of the dataset (the "team" kind
of plan v3, section 1.4; with n = 19 and no cap, the fast-score candidates of section 5).

A source for a paper is another paper of the same field with the same list size (number of authors,
capped at names.LIST_CAP) whose authors share no key with the true list (names.author_key), in the same
citation bin, widened step by step (one bin each way, two, any bin) only until at least ``n`` such
sources are under the reuse cap (``used``, a counter passed in and updated: a paper serves as a false
list at most ``cap`` times). Among those: a source on the same side of the cap first (both longer than
LIST_CAP, so "et al." shows in every option or in none), then the closest publication year, ties by the
fewest uses, then ``rng``. Two sources with the same names count once. When even "any bin" has fewer
than n sources under the cap, the least-used sources over the cap fill the rest and ``over_cap`` says how
many; when fewer than n exist at all, the available ones are returned.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

from ..names import LIST_CAP, author_key, initial_surname

NAME = "real_team"
REUSE_CAP = 3                 # a paper is a false list of the question at most this many times
ANY_BIN = 3                   # the last widening step: bins no longer matter
WINDOWS = (0, 1, 2, ANY_BIN)  # same bin; one bin each way; two bins each way; any bin
WINDOW_NAMES = {0: "the same bin", 1: "one bin each way", 2: "two bins each way", ANY_BIN: "any bin"}


@dataclass(frozen=True)
class Team:
    """One paper as a candidate source: its formatted names and the fields the rule looks at."""
    paper_id: str
    field: str
    size: int                 # min(number of authors, LIST_CAP)
    long: bool                # more than LIST_CAP authors (shown with "et al.")
    bin_index: int
    year: int
    names: tuple[str, ...]    # every author, "initial. surname"
    keys: frozenset[str]      # author_key of every author


@dataclass
class Selection:
    """What ``build`` returns: the lists, their source papers, the widening step and the cap overruns."""
    lists: list[list[str]]
    sources: list[str]
    window: int | None        # a value of WINDOWS; None when no source exists at all
    over_cap: int


class Pool:
    """Every paper as a Team, grouped by (field, size); ``bins`` fixes the order of the citation bins."""

    def __init__(self, papers: list[dict], bins: list[str]):
        self.bin_index = {b: i for i, b in enumerate(bins)}
        self.teams = {p["paper_id"]: _team(p, self.bin_index) for p in papers}
        self.classes: dict[tuple[str, int], list[Team]] = {}
        for t in self.teams.values():
            self.classes.setdefault((t.field, t.size), []).append(t)

    def team(self, paper: dict) -> Team:
        """The Team of a paper dict (paper_id, field, citation_bin, year, authors), from the pool if it is there."""
        return self.teams.get(paper["paper_id"]) or _team(paper, self.bin_index)


def _team(paper: dict, bin_index: dict[str, int]) -> Team:
    authors = list(paper["authors"])
    return Team(
        paper_id=paper["paper_id"], field=paper["field"], size=min(len(authors), LIST_CAP),
        long=len(authors) > LIST_CAP, bin_index=bin_index[paper["citation_bin"]], year=int(paper["year"]),
        names=tuple(initial_surname(a) for a in authors), keys=frozenset(author_key(a) for a in authors),
    )


def make_pool(papers: list[dict], bins: list[str]) -> Pool:
    """The pool of every paper (built once; the same pool serves every call of ``build``)."""
    return Pool(papers, bins)


def build(paper: dict, pool: Pool, n: int, rng: random.Random, used: Counter | None = None,
          cap: int = REUSE_CAP, exclude: frozenset[str] | set[str] = frozenset()) -> Selection:
    """``n`` false lists for ``paper`` by the rule in the module docstring. With ``used`` the reuse cap
    applies and the chosen sources are counted; without it there is no cap (the extra candidates).
    ``exclude``: paper ids never chosen (the question's sources, when the extra candidates are built)."""
    me = pool.team(paper)
    others = [t for t in pool.classes.get((me.field, me.size), [])
              if t.paper_id != me.paper_id and t.paper_id not in exclude and not (t.keys & me.keys)]
    uses = (lambda t: used[t.paper_id]) if used is not None else (lambda t: 0)
    tie = {t.paper_id: rng.random() for t in others}            # drawn in pool order: deterministic

    def rank(t: Team):
        return (t.long != me.long, abs(t.year - me.year), uses(t), tie[t.paper_id])

    chosen: list[Team] = []
    window = None
    for w in WINDOWS:
        inside = [t for t in others if w == ANY_BIN or abs(t.bin_index - me.bin_index) <= w]
        free = [t for t in inside if used is None or uses(t) < cap]
        if len(free) >= n or w == ANY_BIN:
            window = w
            chosen = _distinct(sorted(free, key=rank), n)
            if len(chosen) < n:                                  # over the cap: least used first
                taken = {t.paper_id for t in chosen}
                rest = sorted((t for t in inside if t.paper_id not in taken), key=lambda t: (uses(t),) + rank(t))
                chosen += _distinct(rest, n - len(chosen), chosen)
            break
    over_cap = sum(1 for t in chosen if used is not None and uses(t) >= cap)
    if used is not None:
        for t in chosen:
            used[t.paper_id] += 1
    return Selection(lists=[list(t.names) for t in chosen], sources=[t.paper_id for t in chosen],
                     window=window if chosen else None, over_cap=over_cap)


def _distinct(ranked: list[Team], n: int, already: list[Team] = ()) -> list[Team]:
    """The first ``n`` of ``ranked`` whose names differ from each other and from ``already``."""
    seen = {t.names for t in already}
    out: list[Team] = []
    for t in ranked:
        if len(out) == n:
            break
        if t.names not in seen:
            seen.add(t.names)
            out.append(t)
    return out
