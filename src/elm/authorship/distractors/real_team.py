"""real_team: the wrong options are the author lists of real other papers of the dataset (the "team" kind
of plan v3, section 1.4; with n = 19 and no cap, the fast-score candidates of section 5).

A source for a paper is another paper of the same field, with the same list size (number of authors,
capped at names.LIST_CAP) and on the same side of the cap (a list longer than LIST_CAP is shown as the
first LIST_CAP names and "et al.": a long true list gets long false lists, a short one short ones, so
"et al." never marks an option; a hard constraint of the pool, not a preference), whose authors share
no key with the true list (names.author_keys: surname + first initial of the shown names, so no false
list shows an "S. Kim" that the true list shows too), in the same citation bin, widened step by step to the
neighbouring bins (one bin each way, two, any bin) only until at least ``n`` such sources are under the
reuse cap (``used``, a counter passed in and updated). Among those, at every step: the nearest citation
bin first (so a wider step never takes a far bin while a nearer one has a free source, and "any bin"
still goes outward bin by bin), then the closest publication year, ties by the fewest uses, then
``rng``. Two sources with the same names count once, and names given in ``exclude_lists`` are never
chosen.

The reuse cap is soft: a paper is a false list at most ``cap`` times; when even "any bin" has fewer
than n sources under the cap, the least-used sources over the cap fill the rest (then nearest bin,
closest year) and ``over_cap`` says how many. Only when the pool has fewer than n sources on the true
list's side of the cap at all, the other side fills the rest (under the cap first, then nearest bin,
closest year) and ``et_al_mismatch`` says how many; when fewer than n exist on both sides, the
available ones are returned.

The counter makes the result depend on the order in which the papers are built: a paper built late
finds its neighbours' teams used up. A caller that builds many papers therefore builds them in a
seeded random order (``draw_order``), never in an order sorted by bin, so no bin is served last, and
gives each paper its own seeded generator (``paper_rng``) for the tie-breaks. ``draw_all`` is that loop,
the one every caller uses (the team items and their second draw, the vectors stage's build texts).

The reuse cap and the widening steps are settings (config/base.yaml ``prepare.team``: ``reuse_cap: 3``,
``bin_windows: [0, 1, 2, any]``), read once here; REUSE_CAP, WINDOWS and ANY_BIN are their one owner in
code. N_FALSE (3) stays a constant: the question has four options.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from ...common.config import ConfigError, check_keys, load_config
from ..names import LIST_CAP, author_keys, initial_surnames

NAME = "real_team"
# The text in the seed of every draw by this rule (the order of the papers, each paper's generator). Fixed, not
# NAME: the items of data/prepared/ were drawn with it, so renaming the method never changes them.
SEED_TEXT = "real_team"
N_FALSE = 3                   # false lists in a question (the "team" item), and in a build text of the vectors stage
ANY = "any"                   # the last step of prepare.team.bin_windows in base.yaml: bins no longer matter


def _windows(steps: list) -> tuple[int, ...]:
    """The widening steps of base.yaml ``prepare.team.bin_windows`` as ``build`` reads them: the bin
    distances in order, then ANY_BIN for "any", one more than the widest distance ([0, 1, 2, any] ->
    (0, 1, 2, 3), the values of the ``bin_window`` column). Refused unless the steps start at the same bin
    (0), widen strictly and end with "any", so every draw ends with a selection."""
    steps = list(steps or [])
    numbers = steps[:-1]
    if (not numbers or steps[-1] != ANY or numbers[0] != 0 or any(type(w) is not int for w in numbers)
            or any(b <= a for a, b in zip(numbers, numbers[1:]))):
        raise ConfigError(f"config/base.yaml prepare.team.bin_windows must be bin distances widening from 0, "
                          f"then {ANY!r}; got {steps}")
    return (*numbers, numbers[-1] + 1)


def _window_name(w: int) -> str:
    """How the report names a widening step: "the same bin", "one bin each way", "two bins each way", "any bin"."""
    if w == ANY_BIN:
        return "any bin"
    words = {1: "one bin", 2: "two bins", 3: "three bins", 4: "four bins"}
    return "the same bin" if w == 0 else f"{words.get(w, f'{w} bins')} each way"


_TEAM = check_keys(load_config()["prepare"]["team"], ("reuse_cap", "bin_windows"), "config/base.yaml prepare.team")
REUSE_CAP = int(_TEAM["reuse_cap"])   # a paper is a false list of the question at most this many times (soft)
WINDOWS = _windows(_TEAM["bin_windows"])   # (0, 1, 2, 3): same bin; one bin each way; two bins each way; any bin
ANY_BIN = WINDOWS[-1]                 # the last widening step: bins no longer matter
WINDOW_NAMES = {w: _window_name(w) for w in WINDOWS}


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
    keys: frozenset[str]      # names.author_keys of the shown names (a name without letters has none)


@dataclass
class Selection:
    """What ``build`` returns: the lists, their source papers, the widening step, the cap overruns and
    the lists from the other side of the LIST_CAP ("et al." shown in some options but not all)."""
    lists: list[list[str]]
    sources: list[str]
    window: int | None        # a value of WINDOWS; None when no source exists at all
    over_cap: int
    et_al_mismatch: int = 0


class Pool:
    """Every paper as a Team, grouped by (field, size, long); ``bins`` fixes the order of the citation bins."""

    def __init__(self, papers: list[dict], bins: list[str]):
        self.bin_index = {b: i for i, b in enumerate(bins)}
        self.teams = {p["paper_id"]: _team(p, self.bin_index) for p in papers}
        self.classes: dict[tuple[str, int, bool], list[Team]] = {}
        for t in self.teams.values():
            self.classes.setdefault((t.field, t.size, t.long), []).append(t)

    def team(self, paper: dict) -> Team:
        """The Team of a paper dict (paper_id, field, citation_bin, year, authors), from the pool if it is there."""
        return self.teams.get(paper["paper_id"]) or _team(paper, self.bin_index)

    def side(self, me: Team, long: bool) -> list[Team]:
        """The papers of ``me``'s field and size on one side of the cap (``long``)."""
        return self.classes.get((me.field, me.size, long), [])


def _team(paper: dict, bin_index: dict[str, int]) -> Team:
    authors = list(paper["authors"])
    names = initial_surnames(authors)
    return Team(
        paper_id=paper["paper_id"], field=paper["field"], size=min(len(authors), LIST_CAP),
        long=len(authors) > LIST_CAP, bin_index=bin_index[paper["citation_bin"]], year=int(paper["year"]),
        names=tuple(names), keys=frozenset(author_keys(names)),
    )


def make_pool(papers: list[dict], bins: list[str]) -> Pool:
    """The pool of every paper (built once; the same pool serves every call of ``build``)."""
    return Pool(papers, bins)


def draw_order(papers: list[dict], seed: int | str) -> list[dict]:
    """``papers`` in the order in which ``build`` draws for them under one reuse counter: sorted by
    paper id, then shuffled by ``random.Random(f"{seed}-real_team-order")`` (SEED_TEXT), so the order
    depends on the seed and the set of papers only, never on the order they came in. A file sorted by
    citation bin would otherwise let the low bins use up the sources first and send the top bins far."""
    order = sorted(papers, key=lambda p: p["paper_id"])
    random.Random(f"{seed}-{SEED_TEXT}-order").shuffle(order)
    return order


def paper_rng(seed: int | str, paper_id: str, *salt: str) -> random.Random:
    """The generator of one paper's draw, ``random.Random("<seed>-<paper_id>-real_team")`` (SEED_TEXT), or
    with ``salt`` a further independent draw of the same paper ("<seed>-<paper_id>-real_team-team_b" for
    the second draw): the tie-breaks depend on the seed and the paper only, never on the papers drawn
    before it."""
    return random.Random("-".join((str(seed), paper_id, SEED_TEXT, *salt)))


def draw_all(papers: list[dict], seed: int | str, draw: Callable[[dict, random.Random], object], *salt: str) -> list:
    """``draw(paper, paper_rng(seed, paper_id, *salt))`` for every paper, called in ``draw_order(papers,
    seed)`` and returned in the order of ``papers``: the loop of every caller that draws for many papers
    under one reuse counter (stages/prepare/team_items.py: the team items and their second draw;
    stages/vectors/negatives.py: the build texts). ``draw`` calls ``build`` with the caller's pool and
    counter; the results depend on the seed and the set of papers, not on their order."""
    results = {p["paper_id"]: draw(p, paper_rng(seed, p["paper_id"], *salt)) for p in draw_order(papers, seed)}
    return [results[p["paper_id"]] for p in papers]


def build(paper: dict, pool: Pool, n: int, rng: random.Random, used: Counter | None = None,
          cap: int = REUSE_CAP, exclude: frozenset[str] | set[str] = frozenset(),
          exclude_lists: Iterable[Sequence[str]] = ()) -> Selection:
    """``n`` false lists for ``paper`` by the rule in the module docstring. With ``used`` the reuse cap
    applies and the chosen sources are counted; without it there is no cap (the extra candidates).
    ``exclude``: paper ids never chosen (the question's sources, when the extra candidates are built);
    ``exclude_lists``: name lists never chosen, however many papers carry them (the question's lists)."""
    me = pool.team(paper)
    taken_names = {tuple(names) for names in exclude_lists}

    def fit(t: Team) -> bool:
        return t.paper_id != me.paper_id and t.paper_id not in exclude and not (t.keys & me.keys)

    uses = (lambda t: used[t.paper_id]) if used is not None else (lambda t: 0)
    same_side = [t for t in pool.side(me, me.long) if fit(t)]
    other_side = [t for t in pool.side(me, not me.long) if fit(t)] if me.size == LIST_CAP else []
    tie = {t.paper_id: rng.random() for t in same_side + other_side}   # drawn in pool order: deterministic

    def rank(t: Team):   # nearest bin, then closest year, at every widening step (any bin included)
        return (abs(t.bin_index - me.bin_index), abs(t.year - me.year), uses(t), tie[t.paper_id])

    chosen: list[Team] = []
    window = None
    for w in WINDOWS:
        inside = [t for t in same_side if w == ANY_BIN or abs(t.bin_index - me.bin_index) <= w]
        free = [t for t in inside if used is None or uses(t) < cap]
        if len(free) >= n or w == ANY_BIN:
            window = w
            chosen = _distinct(sorted(free, key=rank), n, taken_names)
            if len(chosen) < n:                                  # over the cap: least used first
                taken = {t.paper_id for t in chosen}
                rest = sorted((t for t in inside if t.paper_id not in taken), key=lambda t: (uses(t),) + rank(t))
                chosen += _distinct(rest, n - len(chosen), taken_names)
            break
    et_al_mismatch = 0
    if len(chosen) < n and other_side:                           # the hard constraint cannot be met
        fallback = sorted(other_side, key=lambda t: (uses(t) >= cap if used is not None else False, uses(t)) + rank(t))
        extra = _distinct(fallback, n - len(chosen), taken_names)
        et_al_mismatch = len(extra)
        chosen += extra
        window = ANY_BIN
    over_cap = sum(1 for t in chosen if used is not None and uses(t) >= cap)
    if used is not None:
        for t in chosen:
            used[t.paper_id] += 1
    return Selection(lists=[list(t.names) for t in chosen], sources=[t.paper_id for t in chosen],
                     window=window if chosen else None, over_cap=over_cap, et_al_mismatch=et_al_mismatch)


def _distinct(ranked: list[Team], n: int, seen: set[tuple[str, ...]]) -> list[Team]:
    """The first ``n`` of ``ranked`` whose names differ from each other and from ``seen`` (which is
    extended with the chosen names, so later calls stay distinct from earlier ones)."""
    out: list[Team] = []
    for t in ranked:
        if len(out) == n:
            break
        if t.names not in seen:
            seen.add(t.names)
            out.append(t)
    return out
