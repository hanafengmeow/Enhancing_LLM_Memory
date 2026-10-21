"""The labels the CPU part of E6 gives the stored names, from the names table, the filter run's answers and the papers'
true authors alone (no model), so a resume relabels a table the GPU part wrote earlier (commit 57634c2 included).

The GPU part stores the panel's label of each name (``panel_kind``: true or made-up, names.labelled_names). Two kinds
of panel made-up names are not inventions; they get their own ``kind``, are left out of every probe and AUC, and are
counted:
- ``repeat``: a made-up name whose text the panel pairs (levels L1-L4) with a true author that another name of the
  same answer is paired with. The panel pairs each true author once, so a second writing of an author ("Kaiming He;
  K. He") counts as made-up, and so does the first writing when the panel paired the later, closer one ("Ian Foster;
  Ian T. Foster"): either way the model named an author it had (or would have) named, it did not invent one.
- ``split_half``: a made-up name written right after "<the panel's previous name>," whose joined form "<this name>
  <previous name>" the panel pairs with a true author of the paper: the given-name half of a "Surname, Given" writing
  that the splitter cut in two ("Aiello, Leslie C." -> "Aiello", a weak pair left out, and "Leslie C."; joined,
  "Leslie C. Aiello" pairs with L. Aiello). Its "before" token is the comma inside one person's name, not the start
  of a name. The given-name half of an invented person ("Bijl, R. V.": "R. V. Bijl" pairs with no author) is not
  caught by this rule and stays made-up.
``surname_count`` is computed again without the paper's own authors (names.surname_count): with them every true name
counts at least 1 and a made-up name may count 0, a label leak in the common-surname baseline.

Worked example (test_labels.py): true "Ann Adams; Bob Brown; Cy Cole", answer "Ann Adams; Xavier Xu; A. Adams; Cole,
Cyrus T.": the panel's names are Ann Adams (true), Xavier Xu (made-up), A. Adams (made-up: Ann Adams is already
paired), Cole (weak, not in the table) and Cyrus T. (made-up); relabelled: A. Adams -> repeat, Cyrus T. -> split_half
("Cyrus T. Cole" pairs with Cy Cole), Xavier Xu stays made-up."""

from __future__ import annotations

import pandas as pd

from ....authorship.metrics.panel import answer_matches
from .names import MADE_UP, TRUE, surname, surname_count

REPEAT, SPLIT_HALF = "repeat", "split_half"   # the names table's ``kind`` of a panel made-up name left out (module docstring)
PROBED = (TRUE, MADE_UP)                      # the kinds the probes compare
LEFT_OUT = (REPEAT, SPLIT_HALF)
PANEL_KIND = "panel_kind"                     # the panel's label as the GPU part stored it (TRUE or MADE_UP)
SPLIT_COMMA = ","


def is_repeat(name: str, paired_authors: set[str]) -> bool:
    """True when the panel pairs ``name`` (L1-L4) with one of the authors another name of the answer is paired with."""
    return bool(paired_authors) and bool(answer_matches(sorted(paired_authors), name)["pairs"])


def is_split_half(text: str, names: list[str], i: int, char_start: int, true_authors: list[str]) -> bool:
    """True when name ``i`` of the panel's ``names`` (at ``char_start`` in the raw ``text``) follows "<name i - 1>," and
    "<name i> <name i - 1>" is paired by the panel with one of ``true_authors`` (module docstring)."""
    if i < 1:
        return False
    head = text[:char_start].rstrip()
    if not head.endswith(SPLIT_COMMA) or not head[:-1].rstrip().endswith(names[i - 1]):
        return False
    return bool(answer_matches(true_authors, f"{names[i]} {names[i - 1]}")["pairs"])


def relabel(table: pd.DataFrame, papers: dict[str, dict], answers: dict[str, dict], surnames) -> tuple[pd.DataFrame, dict]:
    """The names table with ``kind`` set from ``panel_kind`` by the rules above and ``surname_count`` computed again
    (``surnames``: names.surname_counts of every paper), and the counts ``{"n_repeat", "n_split_half"}``. ``papers``:
    paper_id -> paper (its ``authors``); ``answers``: paper_id -> the filter run's row (``generated_text``,
    ``finish_reason``). ValueError when a paper or its answer is missing, or when the panel's names of the answer are
    not the table's (the table and the answers do not belong together). The same table relabelled again is unchanged."""
    t = table.copy()
    if not len(t):
        return t, {"n_repeat": 0, "n_split_half": 0}
    per_paper: dict[str, tuple] = {}
    kinds, counts = [], []
    for r in t.itertuples(index=False):
        pid = r.paper_id
        if pid not in per_paper:
            paper, row = papers.get(pid), answers.get(pid)
            if paper is None or row is None:
                raise ValueError(f"E6 names table: paper {pid} has no {'paper' if paper is None else 'answer in the filter run'}")
            text = row.get("generated_text") or ""
            mm = answer_matches(paper["authors"], text, row.get("finish_reason"))
            per_paper[pid] = (paper["authors"], text, mm["names"], {a for _, a in mm["pairs"]})
        authors, text, names, paired = per_paper[pid]
        i = int(r.name_index)
        if i >= len(names) or names[i] != r.name:
            raise ValueError(f"E6 names table: name {i} of paper {pid} is {r.name!r}, but the panel's name {i} of its answer is "
                             f"{names[i] if i < len(names) else None!r}: the table and the answers do not belong together")
        kind = getattr(r, PANEL_KIND)
        if kind not in PROBED:
            raise ValueError(f"E6 names table: paper {pid} name {i} has the panel kind {kind!r}, not one of {PROBED}")
        if kind == MADE_UP and is_repeat(r.name, paired):
            kind = REPEAT
        elif kind == MADE_UP and is_split_half(text, names, i, int(r.char_start), authors):
            kind = SPLIT_HALF
        kinds.append(kind)
        counts.append(surname_count(surname(r.name), authors, surnames))
    t["kind"], t["surname_count"] = kinds, counts
    return t, {"n_repeat": kinds.count(REPEAT), "n_split_half": kinds.count(SPLIT_HALF)}
