"""A toy label run (two bins; known, recalled, unknown and notsure papers; a few shared authors) for the split tests."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from elm.common.files import sha256_file
from elm.stages.label.results import LABELS_FILE
from elm.stages.prepare.results import papers_file


def toy_labels():
    """80 known papers, 40 recalled papers, 20 unknown papers over the bins 0-2 and 257-512, plus 5 notsure papers. Every paper
    has its own author; a few share one: t00 + u00 share "Y. Wang" in biology (a block across two bins),
    t01 + g00 share "K. Lee" (a known and a recalled paper: never build), t02 is "Yan Wang" in chemistry (same
    person by surname + initial, another field: a different block, a leakage candidate), x0 (notsure)
    shares "Y. Wang" in biology: it joins the block of t00 + u00 when notsure has fractions (base.yaml), and gets
    no part when it has none (the fixture's ``fractions``). ``group_tight`` (the tightened rule) is the same except
    that the known papers t03, t04 and u03 are notsure under it."""
    rows, authors = [], {}

    def add(pid, bin_, group, field="biology", extra=()):
        rows.append({"paper_id": pid, "citation_bin": bin_, "field": field, "group": group, "recall_level": "R0",
                     "mc_team_outcome": "pass", "mc_team_a": 3, "group_tight": group})
        surname = "".join("abcdefghij"[int(c)] if c.isdigit() else c for c in pid)   # letters only: t07 -> tah
        authors[pid] = [f"Q. {surname.capitalize()}own", *extra]

    for b, t, g, c in (("0-2", "t", "g", "c"), ("257-512", "u", "h", "d")):
        for i in range(40):
            add(f"{t}{i:02d}", b, "known")
        for i in range(20):
            add(f"{g}{i:02d}", b, "recalled")
        for i in range(10):
            add(f"{c}{i:02d}", b, "unknown")
    for i in range(5):
        add(f"x{i}", "0-2", "notsure")
    authors["t00"] += ["Y. Wang"]
    authors["u00"] += ["Yan Wang"]
    authors["t01"] += ["K. Lee"]
    authors["g00"] += ["Kim Lee"]
    authors["x0"] += ["Y. Wang"]
    rows[[r["paper_id"] for r in rows].index("t02")]["field"] = "chemistry"
    authors["t02"] += ["Yan Wang"]
    for pid in ("t03", "t04", "u03"):                                         # a = 3: a pass, but not under the tightened rule
        rows[[r["paper_id"] for r in rows].index(pid)]["group_tight"] = "notsure"
    return pd.DataFrame(rows), authors


FLOOR_OK = {"bin": "0-2", "n": 120, "pass_rate": 0.05, "max_pass_rate": 0.1, "exceeded": False, "pass_rate_tight": 0.02,
            "exceeded_tight": False, "n_not_recalled": 118, "pass_rate_not_recalled": 0.05, "pass_rate_not_recalled_tight": 0.02}


def write_card(run, **changed):
    """The toy label run's run.json: complete, checks passed, a floor check that allows both group columns, and the
    sha256 of today's papers_9108.csv (the split compares it with the file whose authors give the blocks)."""
    card = {"run_id": run.name, "model": "qwen/qwen3-32b", "status": "complete", "checks_passed": True,
            "checks": {"floor": FLOOR_OK}, "settings": {"papers_sha256": sha256_file(papers_file())}, **changed}
    (run / "run.json").write_text(json.dumps(card), encoding="utf-8")
    return card


@pytest.fixture()
def toy_label_run(tmp_dir):
    """The toy labels written as a complete label run into ``tmp_dir``, plus the authors."""
    if not papers_file().exists():
        pytest.skip("data/prepared/papers_9108.csv is not built")
    labels, authors = toy_labels()
    run = tmp_dir / "label_toy"
    run.mkdir()
    labels.to_csv(run / LABELS_FILE, index=False)
    write_card(run)
    fractions = {"known": {"build": 0.5, "tune": 0.1, "test": 0.4}, "recalled": {"tune": 0.5, "test": 0.5},
                 "unknown": {"tune": 0.5, "test": 0.5}}
    # the false lists of every paper's team item: three one-name lists of nobody, except that every
    # paper's first false list names "M. Costa", the author of the unknown paper c05 (so c05 leaks as a
    # negative wherever it lands if any build paper exists)
    authors["c05"] = ["M. Costa"]
    false_lists = {pid: [["M. Costa"], ["N. Nobody"], ["O. Nobody"]] for pid in authors}
    return SimpleNamespace(run=run, labels=labels, authors=authors, fractions=fractions, false_lists=false_lists, write_card=write_card,
                           dir=tmp_dir)
