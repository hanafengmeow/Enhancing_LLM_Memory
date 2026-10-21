"""Which answers and which names E6 reads, from the text alone (no model, no tokenizer).

An answer is *mixed* when the panel counts at least one true author named (m > 0) and at least one made-up name
(h > 0): the same answer holds both kinds, so the two differ in what the model did, not in the paper. The names
are the panel's (authorship/metrics/panel.answer_matches, the one scorer): a name in a matched pair (levels L1-L4)
is ``true``, a name among the made-up ones is ``made-up``, and a name of a weak pair (L5, the last name only, which
the panel demotes into both counts) is left out of both kinds and counted (``n_weak``): it is neither a clear recall
nor a clear invention; a name the panel puts in none of the three is left out and counted (``n_unlabelled``; none
expected: the panel's names and its pairs come from the same split). These are the panel's labels (the names table's
``panel_kind``); the CPU part relabels two kinds of panel made-up names that are not inventions (labels.py). Each name is located in the raw answer text (``char_spans``): verbatim, in order
(``span_kind`` VERBATIM), or, when the splitter rewrote it ("Wheeler, Peter" -> "Peter Wheeler"), as the first
";"-chunk from the cursor that holds all its words and at most MAX_EXTRA_CHUNK_WORDS words more (``span_kind``
CHUNK; a longer chunk, e.g. a comma-only list the splitter re-paired, would make the whole answer the name's span,
so it is not taken); a name found neither way is counted (``n_not_in_text``) and left out.

Also two facts of the data: how often a surname (the surname part of the project's identity key, open_answers.
surname) is a true author's over all candidate papers (``surname_counts``) and over the papers other than a name's
own (``surname_count``, the "common surname" baseline: with the paper's own authors every true name would count at
least 1, a label leak), and whether a paper's first author is stored with a full first name (names.has_full_first_name).

Worked example (test_names.py): true "Ann Adams; Bob Brown", answer "A. Adams; Xavier Xu; Brown": "A. Adams" is
true (L4, position 1), "Xavier Xu" is made-up (position 2), "Brown" is weak (L5) and left out; the spans are
(0, 8) and (10, 19) in the text, both verbatim."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from ....authorship.metrics.panel import answer_matches
from ....authorship.names import has_full_first_name
from ..open_answers import surname

TRUE, MADE_UP = "true", "made-up"          # the values of the names table's ``kind``
KINDS = (TRUE, MADE_UP)
VERBATIM, CHUNK = "verbatim", "chunk"      # the values of the names table's ``span_kind``
CHUNK_SEPARATOR = ";"
MAX_EXTRA_CHUNK_WORDS = 2                  # a chunk span may hold the name's words plus at most this many
_WORD = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class Name:
    """One name of a mixed answer: its index among the panel's names (0-based), its 1-based ``position`` in the
    list, the list's length, the text as the panel split it, its ``kind``, the true author it matched (``""`` for a
    made-up name), its characters ``[char_start, char_end)`` in the raw answer and how they were found
    (``span_kind``: VERBATIM or CHUNK)."""

    name_index: int
    position: int
    n_names: int
    name: str
    kind: str
    true_author: str
    char_start: int
    char_end: int
    span_kind: str


def is_mixed(matches: dict) -> bool:
    """True when the answer names a true author and a made-up name (m > 0 and h > 0 of the panel)."""
    return bool(matches["pairs"]) and bool(matches["hallucinated"])


def _words(text: str) -> list[str]:
    return _WORD.findall(text)


def char_spans(text: str, names: list[str]) -> list[tuple[int, int, str] | None]:
    """The characters of each name in ``text`` and how they were found (``(start, end, span_kind)``), searched in
    order from the end of the one before: verbatim, else the first ";"-chunk from there whose words hold all the
    name's words and at most MAX_EXTRA_CHUNK_WORDS more (a name the splitter rewrote); None when neither finds it.
    A name found moves the cursor past it, so a repeated name is found twice."""
    out, cursor = [], 0
    chunks = []
    start = 0
    for part in text.split(CHUNK_SEPARATOR):
        stripped = part.strip()
        if stripped:
            a = start + part.index(stripped)
            chunks.append((a, a + len(stripped)))
        start += len(part) + 1
    for name in names:
        i = text.find(name, cursor) if name else -1
        if i >= 0:
            out.append((i, i + len(name), VERBATIM))
            cursor = i + len(name)
            continue
        want = set(_words(name))
        limit = len(_words(name)) + MAX_EXTRA_CHUNK_WORDS
        hit = next(((a, b) for a, b in chunks
                    if a >= cursor and want and want <= set(_words(text[a:b])) and len(_words(text[a:b])) <= limit), None)
        out.append((hit[0], hit[1], CHUNK) if hit else None)
        if hit:
            cursor = hit[1]
    return out


def labelled_names(true_authors: list[str], text: str | None, finish_reason: str | None = None) -> tuple[list[Name], dict]:
    """The names of one answer with their kind and characters (``Name``, in the answer's order) and the counts
    ``{"mixed", "n_weak", "n_not_in_text", "n_unlabelled"}``: an answer that is not mixed gives no name (``mixed`` 0);
    a weak name, a name not found in the text and a name the panel labels neither way are left out and counted."""
    mm = answer_matches(true_authors, text, finish_reason)
    counts = {"mixed": int(is_mixed(mm)), "n_weak": 0, "n_not_in_text": 0, "n_unlabelled": 0}
    if not counts["mixed"]:
        return [], counts
    matched: dict[str, list[str]] = {}                 # a name written twice: each writing takes one pair
    for model_name, author in mm["pairs"]:
        matched.setdefault(model_name, []).append(author)
    weak = Counter(model_name for model_name, _ in mm["weak"])
    made_up = Counter(mm["hallucinated"]) - weak
    names = mm["names"]
    spans = char_spans(text or "", names)
    out = []
    for i, (name, span) in enumerate(zip(names, spans)):
        if weak[name] > 0:
            weak[name] -= 1
            counts["n_weak"] += 1
            continue
        if matched.get(name):
            kind, author = TRUE, matched[name].pop(0)
        elif made_up[name] > 0:
            made_up[name] -= 1
            kind, author = MADE_UP, ""
        else:
            counts["n_unlabelled"] += 1
            continue
        if span is None:
            counts["n_not_in_text"] += 1
            continue
        out.append(Name(i, i + 1, len(names), name, kind, author, span[0], span[1], span[2]))
    return out, counts


def surname_counts(papers: list[dict]) -> Counter:
    """How many true authors of ``papers`` (every candidate paper: a fixed fact of the dataset) have each surname
    (``open_answers.surname``: the surname part of the identity key; an empty surname is not counted)."""
    c = Counter(surname(a) for p in papers for a in p["authors"])
    c.pop("", None)
    return c


def surname_count(name_surname: str, own_authors: list[str], counts) -> int:
    """How many true authors of the OTHER papers have this surname: ``counts`` (``surname_counts`` of every paper,
    the name's own paper among them) minus the paper's own authors with it. 0 for an empty surname; ValueError when
    the result would be negative (the counts were not taken over the paper's own authors)."""
    if not name_surname:
        return 0
    n = int(counts.get(name_surname, 0)) - sum(surname(a) == name_surname for a in own_authors)
    if n < 0:
        raise ValueError(f"the surname {name_surname!r} is counted {counts.get(name_surname, 0)} times over the papers but its own "
                         f"paper has more such authors: the counts were not taken over that paper")
    return n


def first_author_full_name(paper: dict) -> int:
    """1 when the paper's first author is stored with a full first name ("Shelley Wu"), 0 for initials or none."""
    return int(bool(paper["authors"]) and has_full_first_name(paper["authors"][0]))
