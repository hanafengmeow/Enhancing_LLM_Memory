"""The inputs every entry reads, loaded once (``Inputs``): the papers (title, bin, true authors), the filter run's open
answers scored again by today's panel (every panel column the row stores is replaced by the panel's value, the stored
m, h, u, hr2 are compared and a difference counted: ``rescore_mismatch``; plus what the stored row lacks: Info, Truth,
first_author_anywhere and the names behind the counts, authorship/metrics/panel.answer_matches), its multiple-choice
rows per kind, its noise re-run (scored the same way), and the compare run's open answers scored by the same panel.
An input that is missing or unreadable is recorded in ``missing`` and every entry that needs it is skipped
(``SkipEntry``), never a crash.

Also the two rules every table here follows: ``per_bin`` (one row per citation bin in base.yaml order, then the row
``all``) and ``pick``, ``pick_each`` (the example papers: evenly spaced through a list, no randomness)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from ...authorship.metrics.panel import PANEL_KEYS, answer_matches, panel
from ...authorship.papers import bins_in_order
from ...common.files import spaced_indexes
from ..filter.results import MEASURE_OPEN_KEYS
from ..label.results import label_papers, recall_levels
from .results import ALL

OPEN, MC, NOISE, COMPARE = "open answers", "multiple choice", "noise re-run", "compare run"   # the inputs, as notes name them
# The panel's columns a stored open row holds (parse_class, names, m, h, u, hr2, fa1, first_is_any_true, exact,
# n_names): the table carries today's panel's values, so every entry reads one scorer; the stored COMPARED ones are
# checked against them (``rescore_mismatch``: another scorer than the run's, or a broken row).
STORED_PANEL = tuple(k for k in MEASURE_OPEN_KEYS if k in PANEL_KEYS)
COMPARED = ("m", "h", "u", "hr2")
# The panel's columns a stored open row lacks; computed here for every answer (answer_matches adds the name lists).
RESCORED = ("info", "truth", "first_author_anywhere")
# The columns of the scored table that every entry may rely on (score_open), even when no row has a paper.
SCORED_COLUMNS = ("paper_id", "generated_text", "finish_reason", "title", "citation_bin", "field", "n_authors",
                  *STORED_PANEL, *RESCORED, "scored_names", "pairs", "hallucinated", "unretrieved", "rescore_mismatch",
                  "recall_level")


@dataclass
class EntryResult:
    """What one entry gives the report: its tables, the papers examples.md shows and the notes under them."""
    tables: dict[str, pd.DataFrame]                              # file name -> table
    examples: list[str] = field(default_factory=list)            # the papers examples.md shows
    notes: dict[str, list[str]] = field(default_factory=dict)    # paper_id -> extra lines under its example
    checks: dict = field(default_factory=dict)                   # counts for run.json -> checks.<entry>


class SkipEntry(Exception):
    """An entry cannot be computed from the inputs there are (the reason is written to README.md and run.json)."""


@dataclass
class Inputs:
    settings: dict                                    # base.yaml analysis (n_examples, top_names, team_sizes)
    papers: dict[str, dict]                           # paper_id -> title, citation_bin, field, authors
    open: pd.DataFrame | None = None                  # one row per paper (score_open)
    mc: dict[str, pd.DataFrame] = field(default_factory=dict)   # kind -> its orders (an absent kind: not asked)
    noise: pd.DataFrame | None = None                 # the noise re-run's rows (NOISE_KEYS of the filter stage)
    compare: pd.DataFrame | None = None               # the compare run's answers (score_compare)
    vectors_runs: list[str] = field(default_factory=list)   # E4, E7: the vectors runs read (references, checked complete)
    recall_states_run: str | None = None              # E7: the finished E6 run whose states are read (reference, checked), or None
    missing: dict[str, str] = field(default_factory=dict)   # input -> why it is not there
    _labels: tuple | None = None

    def need(self, *inputs: str) -> None:
        """SkipEntry naming the first input that is missing."""
        for name in inputs:
            if name in self.missing:
                raise SkipEntry(f"no {name}: {self.missing[name]}")

    def kind(self, kind: str) -> pd.DataFrame:
        """The orders of one multiple-choice kind; SkipEntry when the run has none."""
        self.need(MC)
        rows = self.mc.get(kind)
        if rows is None or rows.empty:
            raise SkipEntry(f"the filter run has no multiple-choice rows of kind {kind!r}")
        return rows

    def labels(self) -> pd.DataFrame:
        """The label stage's table of the filter run (label/results.label_papers: recall level, outcome, group,
        second draw), computed once; SkipEntry when the label rules refuse the rows."""
        if self._labels is None:
            self.need(OPEN)
            team = self.kind("team")
            team_b = self.mc.get("team_b")
            papers = pd.DataFrame([{"paper_id": pid, "citation_bin": p["citation_bin"], "field": p["field"]}
                                   for pid, p in self.papers.items()])
            try:
                self._labels = label_papers(self.open, team, papers, team_b if team_b is not None and len(team_b) else None)
            except (ValueError, RuntimeError) as e:
                raise SkipEntry(f"the label rules refuse the rows: {e}") from None
        return self._labels[0]


def differs(stored, new) -> bool:
    """True when a stored count or rate is not the panel's: missing, not a number, NaN, or another value."""
    try:
        s = float(stored)
    except (TypeError, ValueError):
        return True
    return not (math.isfinite(s) and math.isclose(s, float(new), rel_tol=1e-9, abs_tol=1e-12))


def score_open(rows: list[dict], papers: dict[str, dict]) -> tuple[pd.DataFrame, dict]:
    """The stored open rows of the papers in ``papers`` (SCORED_COLUMNS and the row's other columns), with the paper
    (title, citation_bin, field, n_authors). The text is scored again by today's panel with the stored finish_reason:
    the table carries the panel's values of every panel column the row stores (STORED_PANEL) and the RESCORED ones,
    the recall level (the label rule, label/results.recall_levels) on the panel's m and hr2, and the names of
    answer_matches (``scored_names``, ``pairs``, ``hallucinated``, ``unretrieved``). ``rescore_mismatch`` = 1 where a
    stored COMPARED value (m, h, u, hr2) differs from the panel's (``differs``: another scorer than the run's, or a
    broken row such as an HR2 of NaN); the panel's values are used either way, so every table reads one scorer, and
    run.json's count says how far a label run built from the stored counts would differ. Returns the table and the
    counts {n_rows, n_without_paper, n_rescore_mismatch}."""
    out, without = [], 0
    for r in rows:
        p = papers.get(r["paper_id"])
        if p is None:
            without += 1
            continue
        text, reason = r.get("generated_text"), r.get("finish_reason")
        pan = panel(p["authors"], text, reason)
        mm = answer_matches(p["authors"], text, reason)
        mismatch = int(any(differs(r.get(k), pan[k]) for k in COMPARED))
        out.append({**r, **{k: pan[k] for k in STORED_PANEL}, "title": p["title"], "citation_bin": p["citation_bin"],
                    "field": p["field"], "n_authors": len(p["authors"]), **{k: pan[k] for k in RESCORED},
                    "scored_names": mm["names"], "pairs": mm["pairs"], "hallucinated": mm["hallucinated"],
                    "unretrieved": mm["unretrieved"], "rescore_mismatch": mismatch,
                    "recall_level": recall_levels([pan["m"]], [pan["hr2"]])[0]})
    df = pd.DataFrame(out, columns=[*SCORED_COLUMNS, *(k for k in dict.fromkeys(k for r in out for k in r) if k not in SCORED_COLUMNS)])
    return df, {"n_rows": len(rows), "n_without_paper": without, "n_rescore_mismatch": int(df["rescore_mismatch"].sum())}


def score_compare(answers: dict[str, str], papers: dict[str, dict]) -> pd.DataFrame:
    """The compare run's answers ({paper_id: text}) of the papers in ``papers``, scored by the same panel as today's
    (no finish reason: the old runs stored none) so a changed recall level is a changed answer, not another scorer:
    paper_id, generated_text, m, hr2, recall_level."""
    rows = []
    for pid, text in answers.items():
        if pid in papers:
            pan = panel(papers[pid]["authors"], text)
            rows.append({"paper_id": pid, "generated_text": text, "m": pan["m"], "hr2": pan["hr2"]})
    df = pd.DataFrame(rows, columns=["paper_id", "generated_text", "m", "hr2"])
    df["recall_level"] = recall_levels(df["m"], df["hr2"]) if len(df) else []
    return df


def per_bin(df: pd.DataFrame, row, bin_column: str = "citation_bin") -> pd.DataFrame:
    """One row per citation bin present (base.yaml order, authorship/papers.bins_in_order), then ``all``:
    ``{"bin", "n", **row(the bin's rows)}``."""
    out = []
    for b in [*bins_in_order(df[bin_column]), ALL]:
        sub = df if b == ALL else df[df[bin_column] == b]
        out.append({"bin": b, "n": len(sub), **row(sub)})
    return pd.DataFrame(out)


def share(part, whole) -> float:
    """part / whole, NaN for an empty whole."""
    return float(part) / whole if whole else math.nan


def mean(values) -> float:
    """The mean of the finite values, NaN without any."""
    v = pd.to_numeric(pd.Series(list(values), dtype="float64"), errors="coerce").dropna()
    return float(v.mean()) if len(v) else math.nan


def pick(paper_ids, k: int) -> list[str]:
    """``k`` papers evenly spaced through ``paper_ids`` (common/files.spaced_indexes; first and last included)."""
    ids = list(paper_ids)
    return [ids[i] for i in spaced_indexes(len(ids), k)] if ids and k else []


def pick_each(groups, k: int) -> list[str]:
    """``k`` papers taken from several lists in turn (each evenly spaced, ``pick``): one from every non-empty list
    first, then a second from each, ... so an example of every kind is shown when there are enough."""
    picked = [pick(g, k) for g in groups]
    out = []
    for i in range(k):
        for p in picked:
            if i < len(p) and p[i] not in out and len(out) < k:
                out.append(p[i])
    return out
