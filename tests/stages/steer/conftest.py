"""Toy inputs of the steer tests: a complete toy vectors run of method c1 (real mean and pca, two shuffled
vectors; 3 layers x 32 dims like the tiny model; manifest and typical norms), the five real papers with
their team candidates, and the toy split and label run of the vectors tests, all in a temporary folder."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from elm.authorship.papers import load_candidate_papers
from elm.common.config import load_config
from elm.stages.label.results import LABELS_FILE
from elm.stages.prepare.team_items import build_team_items
from elm.stages.split.results import CARD_FILE, PART_COLUMNS, SPLIT_FILE
from elm.stages.vectors.results import (MANIFEST_COLUMNS, MANIFEST_FILE, REAL, SHUFFLED, TYPICAL_NORM_COLUMNS,
                                        TYPICAL_NORM_FILE, manifest_rows, save_vector)

N_LAYERS, HIDDEN = 3, 32
PARTS = [("build", "target"), ("build", "target"), ("tune", "target"), ("tune", "guard"), ("tune", "control")]
TYPICAL = [4.0, 8.0, 16.0]


@pytest.fixture(scope="session")
def five_papers(papers):
    pool = [p for p in load_candidate_papers() if 2 <= len(p["authors"]) <= 4]
    return pool[:5]


@pytest.fixture(scope="session")
def candidates(five_papers):
    """``{paper_id: candidates row}`` of the five papers (the 20 lists and author_first)."""
    _, cands, skipped = build_team_items(load_candidate_papers(), five_papers, load_config()["prepare"]["bins"], 42)
    assert not skipped
    return {c["paper_id"]: c for c in cands}


def write_vectors_run(folder, method="c1", model="Qwen/Qwen3-0.6B", seed=0):
    """A complete vectors run with unit vectors mean and pca (real), shuffled 1 and 2, manifest and typical norms."""
    folder.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    rows = []
    for kind, agg, s, scale in ((REAL, "mean", 0, 1.0), (REAL, "pca", 0, 0.5), (SHUFFLED, "mean", 1, 0.2), (SHUFFLED, "mean", 2, 0.3)):
        v = torch.randn(N_LAYERS, HIDDEN, generator=g)
        nat = v.norm(dim=-1) * scale
        f = save_vector(folder, v, nat, method, kind, agg, s, 10)
        rows += manifest_rows(f.name, method, kind, agg, s, 10, nat)
    pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS)).to_csv(folder / MANIFEST_FILE, index=False)
    pd.DataFrame([{"layer": L, "typical_norm": t, "last_prompt": t, "generated": t, "n_papers": 2, "n_positions": 6}
                  for L, t in enumerate(TYPICAL)], columns=list(TYPICAL_NORM_COLUMNS)).to_csv(folder / TYPICAL_NORM_FILE, index=False)
    (folder / "run.json").write_text(json.dumps({"run_id": folder.name, "model": model, "status": "complete", "step": "vectors"}),
                                     encoding="utf-8")
    return folder


def write_split_and_labels(folder, five_papers, model="Qwen/Qwen3-0.6B"):
    label = folder / "label_toy"
    label.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"paper_id": p["paper_id"], "citation_bin": p["citation_bin"], "field": p["field"], "recall_level": "R0",
                   "mc_team_outcome": "pass", "group": g, "margin_all": -1.0} for p, (_, g) in zip(five_papers, PARTS)]
                 ).to_csv(label / LABELS_FILE, index=False)
    (label / "run.json").write_text(json.dumps({"run_id": label.name, "model": model, "status": "complete"}), encoding="utf-8")
    split = folder / "toy"
    split.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{"paper_id": p["paper_id"], "citation_bin": p["citation_bin"], "group": g, "block_id": i, "part": part}
                       for i, (p, (part, g)) in enumerate(zip(five_papers, PARTS))], columns=list(PART_COLUMNS))
    df.to_csv(split / SPLIT_FILE, index=False)
    (split / CARD_FILE).write_text(json.dumps({"name": "toy", "source_run": str(label), "label_run": str(label)}), encoding="utf-8")
    return label, split, df


@pytest.fixture()
def toy(tmp_dir, five_papers, candidates, monkeypatch):
    """A toy vectors run, the toy split (read from ``tmp_dir``) and the candidates (patched into the pipeline)."""
    import elm.stages.split.results as split_results
    from elm.stages.steer import pipeline
    vectors = write_vectors_run(tmp_dir / "vectors_c1")
    label, split, split_df = write_split_and_labels(tmp_dir, five_papers)
    monkeypatch.setattr(split_results, "splits_dir", lambda: tmp_dir)
    monkeypatch.setattr(pipeline, "load_candidates", lambda: candidates)
    return SimpleNamespace(dir=tmp_dir, vectors=vectors, label=label, split=split, split_df=split_df, candidates=candidates)
