"""Toy inputs of the vectors tests, written into a temporary folder: a toy split from a toy label run
(``toy``: five real papers, 3 known build papers, 1 known tune paper, 1 unknown tune paper; their team items from the real
pool of papers_9108.csv) and a second one (``pool``: eight real papers of one field with the same number of
authors and no shared author key, 6 known build papers, 1 known tune paper, 1 unknown tune paper), where a pool of build
papers alone gives every build paper its three false lists."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from elm.authorship.names import author_key
from elm.authorship.papers import load_candidate_papers
from elm.common.config import load_config
from elm.stages.label.results import LABELS_FILE
from elm.stages.prepare.team_items import build_team_items
from elm.stages.split.results import CARD_FILE, PART_COLUMNS, SPLIT_FILE

N_PAPERS = 5
PARTS = [("build", "known"), ("build", "known"), ("build", "known"), ("tune", "known"), ("tune", "unknown")]
MARGINS = [-1.0, -0.5, float("nan"), -2.0, -3.0]
OUTCOMES = ["strong", "pass", "strong", "pass", "fail"]

POOL_N_BUILD = 6
POOL_PARTS = [("build", "known")] * POOL_N_BUILD + [("tune", "known"), ("tune", "unknown")]
POOL_MARGINS = [-1.0, -0.5, float("nan"), -2.0, -1.5, -0.8, -2.0, -3.0]
POOL_OUTCOMES = ["strong", "pass", "strong", "pass", "strong", "pass", "pass", "fail"]


@pytest.fixture(scope="session")
def five_papers(papers):
    """Five real papers with 2-4 authors (the three of the shared fixture first)."""
    pool = [p for p in load_candidate_papers() if 2 <= len(p["authors"]) <= 4]
    return pool[:N_PAPERS]


@pytest.fixture(scope="session")
def team_items(five_papers):
    """``(items, candidates)`` of the five papers by paper id, built with the real_team distractor."""
    items, cands, skipped = build_team_items(load_candidate_papers(), five_papers, load_config()["prepare"]["bins"], 42)
    assert not skipped
    return {it["paper_id"]: it for it in items}, {c["paper_id"]: c for c in cands}


@pytest.fixture(scope="session")
def pool_papers(papers):
    """Eight real papers of one field with the same number of authors (2-4) and pairwise no shared author
    key (the largest such class, greedily, in file order): six known build papers, then a known tune paper and an
    unknown tune paper (POOL_PARTS)."""
    classes: dict[tuple, list[dict]] = {}
    for p in load_candidate_papers():
        if 2 <= len(p["authors"]) <= 4:
            classes.setdefault((p["field"], len(p["authors"])), []).append(p)
    for key in sorted(classes, key=lambda k: (-len(classes[k]), k)):
        chosen, keys = [], set()
        for p in classes[key]:
            k = {author_key(a) for a in p["authors"]}
            if not (k & keys):
                chosen.append(p)
                keys |= k
            if len(chosen) == len(POOL_PARTS):
                return chosen
    pytest.skip(f"no field has {len(POOL_PARTS)} papers of one size without a shared author key")


@pytest.fixture(scope="session")
def pool_items(pool_papers):
    """The team items of the eight pool papers by paper id (false lists from the real pool of every paper)."""
    items, _, skipped = build_team_items(load_candidate_papers(), pool_papers, load_config()["prepare"]["bins"], 42)
    assert not skipped
    return {it["paper_id"]: it for it in items}


def toy_split_df(papers, parts=PARTS) -> pd.DataFrame:
    rows = [{"paper_id": p["paper_id"], "citation_bin": p["citation_bin"], "group": g, "block_id": i, "part": part}
            for i, (p, (part, g)) in enumerate(zip(papers, parts))]
    return pd.DataFrame(rows, columns=list(PART_COLUMNS))


def toy_labels_df(papers, parts=PARTS, margins=MARGINS, outcomes=OUTCOMES, tight=None) -> pd.DataFrame:
    """``tight``: each paper's group under the tightened rule (the label run's ``group_tight``); None = the same as
    its group."""
    tight = [g for _, g in parts] if tight is None else list(tight)
    return pd.DataFrame([{"paper_id": p["paper_id"], "citation_bin": p["citation_bin"], "field": p["field"],
                          "recall_level": "R0", "mc_team_outcome": o, "group": g, "group_tight": t, "margin_all": m}
                         for p, (_, g), m, o, t in zip(papers, parts, margins, outcomes, tight)])


def write_toy_runs(folder, papers, model="Qwen/Qwen3-0.6B", name="toy", parts=PARTS, margins=MARGINS, outcomes=OUTCOMES,
                   tight=None):
    """A complete toy label run and the split ``name`` made from it, under ``folder``; returns their paths."""
    label = folder / f"label_{name}"
    label.mkdir(parents=True, exist_ok=True)
    toy_labels_df(papers, parts, margins, outcomes, tight).to_csv(label / LABELS_FILE, index=False)
    (label / "run.json").write_text(json.dumps({"run_id": label.name, "model": model, "status": "complete"}), encoding="utf-8")
    split = folder / name
    split.mkdir(parents=True, exist_ok=True)
    toy_split_df(papers, parts).to_csv(split / SPLIT_FILE, index=False)
    (split / CARD_FILE).write_text(json.dumps({"name": name, "source_run": str(label), "label_run": str(label), "seed": 42}),
                                   encoding="utf-8")
    return label, split


def _runs(tmp_dir, monkeypatch, papers, **kw):
    import elm.stages.split.results as split_results
    label, split = write_toy_runs(tmp_dir, papers, **kw)
    monkeypatch.setattr(split_results, "splits_dir", lambda: tmp_dir)
    return SimpleNamespace(dir=tmp_dir, label=label, split=split, split_df=toy_split_df(papers, kw.get("parts", PARTS)),
                           labels=toy_labels_df(papers, kw.get("parts", PARTS), kw.get("margins", MARGINS), kw.get("outcomes", OUTCOMES),
                                                kw.get("tight")))


@pytest.fixture()
def toy_runs(tmp_dir, five_papers, monkeypatch):
    """The toy label run and split ``toy`` written into ``tmp_dir``; the split stage reads splits from there."""
    return _runs(tmp_dir, monkeypatch, five_papers)


@pytest.fixture()
def pool_runs(tmp_dir, pool_papers, monkeypatch):
    """The label run and split ``pool`` of the eight pool papers, written into ``tmp_dir``."""
    return _runs(tmp_dir, monkeypatch, pool_papers, name="pool", parts=POOL_PARTS, margins=POOL_MARGINS, outcomes=POOL_OUTCOMES)
