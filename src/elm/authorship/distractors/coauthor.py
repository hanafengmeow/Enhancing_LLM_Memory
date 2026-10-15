"""The "coauthor" kind of wrong option (plan v3, section 1.4): the true author list with ONE position replaced
by a real co-author of the first author. The three wrong options replace the same position, each with a
different co-author, so every option shares all the other names and none of them is the "centre" option
(the old team's one-swap items replaced a different author in each wrong option, and the true list was then
the only option sharing names with all three: 88.0% of their multi-author items, checked 2026-10-13).

Rule, for one paper (its author list as stored, and the first author's co-authors fetched from Semantic
Scholar, stages/prepare/fetch/coauthors_s2.py):
- the position is drawn from 2..min(n authors, 8) (1-based): never the first author, and always among the
  8 names the question shows (names.LIST_CAP), so the change is visible; a single-author paper gets no item;
- a co-author can stand in when its name has a first name and a surname (names.valid_key), it is not an
  author of this paper (names.author_keys: surname + first initial of the shown form, particles and accents
  removed, so "J. A. van der Vliet" is the stored "J. Vliet" and "Sanghyun Kim" the stored "Sanghyun (Hugh)
  Kim", both shown "S. Kim"; nor read the other way round, first word as the surname and
  the last word's initial, ``reversed_key``, so "Qiang Xiao" is the stored "X. Qiang": names in the
  surname-first order of Chinese, Japanese and Korean are written both ways round), its "initial. surname"
  is written in Latin letters like the stored names (a Cyrillic or Chinese spelling would mark the wrong options by their script), and its key
  differs from the other two picked;
- the three co-authors are drawn uniformly from those that can stand in, with a generator seeded per paper,
  so an item never depends on the order in which the papers are built. Uniform, not the most frequent
  collaborators: the items are not all built from each first author's two or three closest colleagues; the
  number of shared papers of each pick is kept in the item, so a harder subset can be analysed later.

Names are written "initial. surname" (names.initial_surname), like the team kind's options: on 36,907
authors that appear in both the stored lists and Semantic Scholar, the two sources give the same
"initial. surname" for 97.9% (2026-10-14); most of the rest differ only in accents.
"""

from __future__ import annotations

import random
import unicodedata

from ..names import LIST_CAP, author_keys, initial_surname, initial_surnames, shown_key, valid_key
from .real_team import N_FALSE      # wrong options in a question (3), owned by the team kind

NAME = "coauthor"
# The text in the seed of each paper's generator. Fixed, not NAME: the items of data/prepared/ were drawn with
# it, so renaming the method never changes them.
SEED_TEXT = "coauthor"
NO_COAUTHORS = "no co-author list"   # the reasons a paper gets no item (counted in the build report)
SINGLE_AUTHOR = "single author"
TOO_FEW = "fewer than 3 co-authors who can stand in"


def latin(text: str) -> bool:
    """Every letter of ``text`` is a Latin letter (accented ones included)."""
    return all("LATIN" in unicodedata.name(c, "") for c in text if c.isalpha())


def reversed_key(name: str) -> str | None:
    """The author key of ``name`` read the other way round: its first word as the surname and the initial
    of its last word ("Qiang Xiao" -> "qiang_x", the key of the stored "X. Qiang"; "Hai-Na Lei" ->
    "haina_l", the key of "Lei Haina"); None for a name of one word. The shown form's key
    (``names.shown_key``), like every key it is compared with."""
    words = name.split()
    return shown_key(f"{words[-1]} {words[0]}") if len(words) >= 2 else None


def stand_ins(true_authors: list[str], coauthors: list[dict]) -> list[dict]:
    """The co-authors that can replace a true author, in the order given (most shared papers first),
    each once by key, with its shown name ``shown``. A co-author whose key, or whose ``reversed_key``,
    is the key of an author of the paper is left out. Every key is the shown form's (``names.author_keys``,
    ``names.shown_key``): the model compares the names it sees."""
    authors = author_keys(true_authors)
    taken = set(authors)
    out = []
    for c in coauthors:
        name = c.get("name") or ""
        key, shown = shown_key(name), initial_surname(name)
        if (not valid_key(key) or key.endswith("_") or key in taken or reversed_key(name) in authors
                or not latin(shown)):
            continue
        taken.add(key)
        out.append({**c, "shown": shown})
    return out


def build(paper_id: str, true_authors: list[str], coauthors: list[dict] | None, seed: int) -> tuple[dict | None, str]:
    """``(item fields, "")`` for one paper, or ``(None, reason)``. The fields: ``options`` (canonical order:
    the true list, then the three wrong lists; every name "initial. surname"), ``swap_position`` (1-based),
    ``swapped_out`` (the true author at that position), ``swapped_in``, ``swapped_in_ids``,
    ``swapped_in_shared_papers`` (the three co-authors, their Semantic Scholar ids and how many papers each
    shares with the first author) and ``n_stand_ins`` (how many co-authors could have been drawn)."""
    if coauthors is None:
        return None, NO_COAUTHORS
    if len(true_authors) < 2:
        return None, SINGLE_AUTHOR
    pool = stand_ins(true_authors, coauthors)
    if len(pool) < N_FALSE:
        return None, TOO_FEW
    rng = random.Random(f"{seed}:{SEED_TEXT}:{paper_id}")
    position = rng.randrange(1, min(len(true_authors), LIST_CAP))          # 0-based; never 0 (the first author)
    picks = rng.sample(pool, N_FALSE)
    true = initial_surnames(true_authors)
    options = [true] + [true[:position] + [p["shown"]] + true[position + 1:] for p in picks]
    return {"options": options, "swap_position": position + 1, "swapped_out": true[position],
            "swapped_in": [p["shown"] for p in picks], "swapped_in_ids": [p["author_id"] for p in picks],
            "swapped_in_shared_papers": [int(p["n_shared_papers"]) for p in picks], "n_stand_ins": len(pool)}, ""
