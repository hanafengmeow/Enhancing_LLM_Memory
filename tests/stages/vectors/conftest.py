"""Toy inputs of the vectors tests: five real papers with their team items (built from the real pool of
papers_9108.csv), a toy split from a label run (3 build targets, 1 tune target, 1 tune control) and a
toy label run (margins, outcomes), both written into a temporary folder."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from elm.authorship.papers import load_candidate_papers
from elm.common.config import load_config
from elm.stages.label.results import LABELS_FILE
from elm.stages.prepare.team_items import build_team_items
from elm.stages.split.results import CARD_FILE, PART_COLUMNS, SPLIT_FILE

N_PAPERS = 5
PARTS = [("build", "target"), ("build", "target"), ("build", "target"), ("tune", "target"), ("tune", "control")]
MARGINS = [-1.0, -0.5, float("nan"), -2.0, -3.0]
OUTCOMES = ["strong", "pass", "strong", "pass", "fail"]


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


def toy_split_df(five_papers) -> pd.DataFrame:
    rows = [{"paper_id": p["paper_id"], "citation_bin": p["citation_bin"], "group": g, "block_id": i, "part": part}
            for i, (p, (part, g)) in enumerate(zip(five_papers, PARTS))]
    return pd.DataFrame(rows, columns=list(PART_COLUMNS))


def toy_labels_df(five_papers) -> pd.DataFrame:
    return pd.DataFrame([{"paper_id": p["paper_id"], "citation_bin": p["citation_bin"], "field": p["field"],
                          "recall_level": "R0", "mc_team_outcome": o, "group": g, "margin_all": m}
                         for p, (_, g), m, o in zip(five_papers, PARTS, MARGINS, OUTCOMES)])


def write_toy_runs(folder, five_papers, model="Qwen/Qwen3-0.6B"):
    """A complete toy label run and the split ``toy`` made from it, under ``folder``; returns their paths."""
    label = folder / "label_toy"
    label.mkdir(parents=True, exist_ok=True)
    toy_labels_df(five_papers).to_csv(label / LABELS_FILE, index=False)
    (label / "run.json").write_text(json.dumps({"run_id": label.name, "model": model, "status": "complete"}), encoding="utf-8")
    split = folder / "toy"
    split.mkdir(parents=True, exist_ok=True)
    toy_split_df(five_papers).to_csv(split / SPLIT_FILE, index=False)
    (split / CARD_FILE).write_text(json.dumps({"name": "toy", "source_run": str(label), "label_run": str(label), "seed": 42}),
                                   encoding="utf-8")
    return label, split


@pytest.fixture()
def toy_runs(tmp_dir, five_papers, monkeypatch):
    """The toy label run and split written into ``tmp_dir``; the split stage reads splits from there."""
    import elm.stages.split.results as split_results
    label, split = write_toy_runs(tmp_dir, five_papers)
    monkeypatch.setattr(split_results, "splits_dir", lambda: tmp_dir)
    return SimpleNamespace(dir=tmp_dir, label=label, split=split, split_df=toy_split_df(five_papers),
                           labels=toy_labels_df(five_papers))
