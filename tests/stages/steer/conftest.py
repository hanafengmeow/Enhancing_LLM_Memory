"""Toy inputs of the steer tests: a complete toy vectors run of method c1 (real mean and pca, two shuffled
vectors; 3 layers x 32 dims like the tiny model; manifest and typical norms; built from the toy split), the five
real papers with their team candidates, the toy split and label run of the vectors tests, all in a temporary
folder; and the hand-written settings and effects of the summary and keep-rule tests (``toy_rows``,
``selection_table``: the report's own functions over results.accumulate_effects, on rows held in memory)."""

import json
import math
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from elm.authorship.papers import load_candidate_papers
from elm.common.config import load_config
from elm.common.files import sha256_file
from elm.stages.label.results import LABELS_FILE
from elm.stages.prepare.team_items import build_team_items
from elm.stages.split.results import CARD_FILE, PART_COLUMNS, SPLIT_FILE
from elm.stages.steer.report import summary_from_stats, with_unknown_z
from elm.stages.steer.results import BASELINE, accumulate_effects
from elm.stages.steer.settings import Setting, baseline_dict
from elm.stages.vectors.results import (MANIFEST_COLUMNS, MANIFEST_FILE, REAL, SHUFFLED, TYPICAL_NORM_COLUMNS,
                                        TYPICAL_NORM_FILE, manifest_rows, save_vector)

N_LAYERS, HIDDEN = 3, 32
PARTS = [("build", "known"), ("build", "known"), ("tune", "known"), ("tune", "recalled"), ("tune", "unknown")]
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


def write_vectors_run(folder, method="c1", model="Qwen/Qwen3-0.6B", seed=0, split_sha256=None):
    """A complete vectors run with unit vectors mean and pca (real), shuffled 1 and 2, manifest and typical norms;
    ``split_sha256``: the split it says it was built from (the steer stage compares it with its own)."""
    folder.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    rows = []
    for kind, agg, s, scale in ((REAL, "mean", 0, 1.0), (REAL, "pca", 0, 0.5), (SHUFFLED, "mean", 1, 0.2), (SHUFFLED, "mean", 2, 0.3)):
        v = torch.randn(N_LAYERS, HIDDEN, generator=g)
        nat = v.norm(dim=-1) * scale
        f = save_vector(folder, v, nat, method, kind, agg, s, 10)
        rows += manifest_rows(f.name, method, kind, agg, s, 10, nat, ["known"], "group", None)
    pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS)).to_csv(folder / MANIFEST_FILE, index=False)
    pd.DataFrame([{"layer": L, "typical_norm": t, "last_prompt": t, "generated": t, "n_papers": 2, "n_positions": 6}
                  for L, t in enumerate(TYPICAL)], columns=list(TYPICAL_NORM_COLUMNS)).to_csv(folder / TYPICAL_NORM_FILE, index=False)
    (folder / "run.json").write_text(json.dumps({"run_id": folder.name, "model": model, "status": "complete", "step": "vectors",
                                                 "settings": {"method": method, "split_sha256": split_sha256}}), encoding="utf-8")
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
    """A toy vectors run built from the toy split, the toy split (read from ``tmp_dir``) and the candidates
    (patched into the pipeline)."""
    import elm.stages.split.results as split_results
    from elm.stages.steer import pipeline
    label, split, split_df = write_split_and_labels(tmp_dir, five_papers)
    sha = sha256_file(split / SPLIT_FILE)
    vectors = write_vectors_run(tmp_dir / "vectors_c1", split_sha256=sha)
    monkeypatch.setattr(split_results, "splits_dir", lambda: tmp_dir)
    monkeypatch.setattr(pipeline, "load_candidates", lambda: candidates)
    return SimpleNamespace(dir=tmp_dir, vectors=vectors, label=label, split=split, split_df=split_df, candidates=candidates,
                           split_sha256=sha)


# ── hand-written settings and effects (the summary and keep-rule tests) ──

V = Setting("real", "c1", "mean", 0, 4, 0.1, "p1_and_generated", 1)
V_MINUS = Setting("real", "c1", "mean", 0, 4, 0.1, "p1_and_generated", -1)
W = Setting("real", "c2", "pca", 0, 8, 0.2, "p1_and_generated", 1)
CONTROLS = [Setting("random", "none", "none", k, 4, 0.1, "p1_and_generated", 1) for k in (1, 2, 3)]
CONTROLS8 = [Setting("random", "none", "none", k, 8, 0.2, "p1_and_generated", 1) for k in (1, 2)]
SETTINGS = [V, V_MINUS, W, *CONTROLS, *CONTROLS8]
GRID = [baseline_dict(), *[s.to_dict() for s in SETTINGS]]
EFFECTS = {V.setting_id: 1.0, V_MINUS.setting_id: 2.0, W.setting_id: 0.2, CONTROLS[0].setting_id: 0.1, CONTROLS[1].setting_id: 0.2,
           CONTROLS[2].setting_id: 0.3, CONTROLS8[0].setting_id: 0.5, CONTROLS8[1].setting_id: -0.1}   # -v "wins" but is never eligible

# a toy ranking of 10 real settings and 6 controls (the spread rule)
REAL10 = [Setting("real", "c1", "mean", 0, L, a, "p1_and_generated", 1) for L in (0, 4, 8, 12, 16) for a in (0.1, 0.2)]
CTRL6 = [Setting("random", "none", "none", k, L, 0.1, "p1_and_generated", 1) for L in (0, 4) for k in (1, 2, 3)]
GRID16 = [baseline_dict(), *[s.to_dict() for s in REAL10 + CTRL6]]
EFFECTS16 = {**{s.setting_id: 1.0 - 0.1 * i for i, s in enumerate(REAL10)},                       # 1.0, 0.9, ..., 0.1
             **dict(zip([c.setting_id for c in CTRL6], [0.95, 0.55, 0.15, -0.5, 0.0, 0.35]))}


def toy_rows(papers=("a", "b", "c"), effects=EFFECTS) -> pd.DataFrame:
    """Score-like rows: paper i has margin_all i under the baseline and i + the setting's effect under a setting
    (margin_pos1 i - the effect)."""
    rows = []
    for i, pid in enumerate(papers):
        base = float(i)
        rows.append({"paper_id": pid, "setting_id": BASELINE, "margin_all": base, "margin_pos1": base})
        for sid, e in effects.items():
            rows.append({"paper_id": pid, "setting_id": sid, "margin_all": base + e, "margin_pos1": base - e})
    return pd.DataFrame(rows)


def _records(rows: pd.DataFrame) -> list[dict]:
    return [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()} for r in rows.to_dict("records")]


def stats_of(rows: pd.DataFrame, metrics, group_of=None) -> dict[str, pd.DataFrame]:
    """results.accumulate_effects on rows held in memory (one part)."""
    recs = _records(rows)
    return accumulate_effects([r for r in recs if r["setting_id"] == BASELINE], [recs], metrics, group_of)


def selection_table(rows: pd.DataFrame, grid: list[dict], metrics) -> pd.DataFrame:
    """The selection table (SUMMARY_COLUMNS) of a rows table of known papers, as report.summarize builds it
    (``unknown_z_cell`` empty)."""
    stats = stats_of(rows, metrics).get("", pd.DataFrame(columns=["setting_id", "metric", "n", "mean", "effect"]))
    return with_unknown_z(summary_from_stats(stats, grid), None)
