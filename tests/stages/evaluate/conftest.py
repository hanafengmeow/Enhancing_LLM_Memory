"""Toy inputs of the evaluate tests: fourteen papers (two fields, two bins; one unknown tune paper shares an author
with a build paper), a toy label run, a toy split (2 build papers, 12 tune papers), a toy steer run of mode
score (the fast score of v, -v and the controls in shards, kept with the spread rule) and a toy steer run of
mode answers that continued it, whose real setting v names the true authors (a known effect) while the
baseline and the random controls name made-up ones. Both steer runs record the split they read (its name and
sha256, as the steer stage does); ``toy.use_split`` makes another split the toy's (a test part, other groups)."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from elm.authorship.metrics.panel import panel
from elm.common.files import sha256_file
from elm.stages.evaluate import tables
from elm.stages.label.results import LABELS_FILE, load_labels
from elm.stages.split.results import PART_COLUMNS
from elm.stages.steer.results import ANSWERS_FILE, BASELINE, GRID_FILE, KEPT_FILE, load_answers, load_grid
from elm.stages.steer.settings import Setting, baseline_dict
from elm.stages.steer.shards import ScoreStore

SURNAMES = ["Wang", "Costa", "Park", "Novak", "Okafor", "Lind", "Ibarra", "Kato", "Moreau", "Singh", "Fischer", "Haddad", "Reyes", "Tanaka"]
#              part,   group,     outcome,  level
ROLES = [("build", "known", "strong", "R0"), ("build", "known", "pass", "R0"),
         ("tune", "known", "strong", "R0"), ("tune", "known", "pass", "R1"), ("tune", "known", "strong", "R1"), ("tune", "known", "pass", "R0"),
         ("tune", "known", "strong", "R0"), ("tune", "known", "pass", "R0"), ("tune", "known", "strong", "R1"), ("tune", "known", "pass", "R1"),
         ("tune", "recalled", "strong", "R2"), ("tune", "recalled", "strong", "R2"),
         ("tune", "unknown", "fail", "R0"), ("tune", "unknown", "fail", "R0")]
RECALLED_PAPERS, LEAKING_UNKNOWN, V_MISSES = (10, 11), 12, 5
V = Setting("real", "c1", "mean", 0, 4, 0.1, "p1_and_generated", 1)
MINUS = Setting("real", "c1", "mean", 0, 4, 0.1, "p1_and_generated", -1)
CONTROLS = [Setting("random", "none", "none", k, 4, 0.1, "p1_and_generated", 1) for k in (1, 2)]
S2_EFFECTS = {V.setting_id: 2.0, MINUS.setting_id: -1.0, CONTROLS[0].setting_id: 0.5, CONTROLS[1].setting_id: 0.1}   # the fast score's effects
BANDS = {V.setting_id: "top", MINUS.setting_id: "bottom", CONTROLS[0].setting_id: "control", CONTROLS[1].setting_id: "control"}
Z_CELLS = {V.setting_id: 3.0, MINUS.setting_id: -2.0, CONTROLS[0].setting_id: 0.7, CONTROLS[1].setting_id: -0.7}   # their z within the cell


def toy_papers() -> list[dict]:
    papers = []
    for i, s in enumerate(SURNAMES):
        papers.append({"paper_id": f"p{i:02d}", "title": f"Paper {i}", "year": 2000 + i, "field": "biology" if i % 2 == 0 else "chemistry",
                       "citations": 10 * i, "citation_bin": "0-2" if i < 7 else "257-512",
                       "authors": [f"Yan {s}", f"Bo {s}sen"]})
    papers[LEAKING_UNKNOWN]["authors"][1] = "Y. Wang"            # the unknown tune paper shares "wang_y" with the known build paper p00
    return papers


def answer_of(paper: dict, setting_id: str, i: int) -> str:
    """v names the true authors (every paper but one); -v refuses; the controls name one true author for
    every fourth paper, else made-up people; the baseline names one made-up person, the recalled papers right."""
    a, b = paper["authors"]
    fake = f"Zed Q{i}; Ida R{i}"
    if setting_id == V.setting_id:
        return f"{a}; {b}" if i != V_MISSES else fake
    if setting_id == BASELINE:
        return f"{a}; {b}" if i in RECALLED_PAPERS else fake.split(";")[0]
    if setting_id == MINUS.setting_id:
        return "I do not know the authors."
    return f"{a}; Zed Q{i}" if i % 4 == 0 else fake


def write_toy(folder):
    papers = toy_papers()
    label = folder / "label_toy"
    label.mkdir(parents=True)
    pd.DataFrame([{"paper_id": p["paper_id"], "citation_bin": p["citation_bin"], "field": p["field"], "recall_level": lv,
                   "mc_team_outcome": oc, "group": g, "margin_all": -1.0} for p, (_, g, oc, lv) in zip(papers, ROLES)]
                 ).to_csv(label / LABELS_FILE, index=False)
    (label / "run.json").write_text(json.dumps({"run_id": label.name, "model": "Qwen/Qwen3-0.6B", "status": "complete"}), encoding="utf-8")
    split_df = pd.DataFrame([{"paper_id": p["paper_id"], "citation_bin": p["citation_bin"], "group": g, "block_id": i, "part": part}
                             for i, (p, (part, g, _, _)) in enumerate(zip(papers, ROLES))], columns=list(PART_COLUMNS))
    grid = [baseline_dict(), V.to_dict(), MINUS.to_dict(), *[c.to_dict() for c in CONTROLS]]
    settings = [V, MINUS, *CONTROLS]
    steered = [p for i, p in enumerate(papers) if ROLES[i][0] != "build"]
    # the score run: margin_all = a paper offset + the setting's effect, in shards; kept with the spread rule
    score = folder / "score_toy"
    score.mkdir()
    (score / GRID_FILE).write_text(json.dumps(grid), encoding="utf-8")
    store = ScoreStore(score, settings)
    for i, p in enumerate(steered):
        store.append([{"paper_id": p["paper_id"], "setting_id": BASELINE, "margin_all": -1.0 - i, "margin_pos1": 0.0, "batch_id": "x"}])
        store.append([{"paper_id": p["paper_id"], "setting_id": s.setting_id, "margin_all": -1.0 - i + S2_EFFECTS[s.setting_id], "margin_pos1": 0.0,
                       "batch_id": "x"} for s in settings])
    store.write_index()
    ranked = sorted(settings, key=lambda s: -S2_EFFECTS[s.setting_id])
    kept = {"mode": "score", "metric": "margin_all", "rule": {"rule": "spread"},
            "settings": [{**s.to_dict(), "effect": S2_EFFECTS[s.setting_id], "z_cell": Z_CELLS[s.setting_id], "z_pooled": None, "rank": ranked.index(s) + 1,
                          "band": BANDS[s.setting_id]} for s in [V, MINUS, *CONTROLS]]}
    (score / KEPT_FILE).write_text(json.dumps(kept), encoding="utf-8")
    (score / "run.json").write_text(json.dumps({"run_id": score.name, "model": "Qwen/Qwen3-0.6B", "status": "complete", "mode": "score"}),
                                    encoding="utf-8")
    # the answers run, continued from the score run
    steer = folder / "steer_toy"
    steer.mkdir()
    (steer / GRID_FILE).write_text(json.dumps(grid), encoding="utf-8")
    rows = []
    for s in grid:
        for i, p in enumerate(papers):
            if ROLES[i][0] == "build":
                continue
            text = answer_of(p, s["setting_id"], i)
            rows.append({"paper_id": p["paper_id"], "setting_id": s["setting_id"], "generated_text": text, "finish_reason": "stop",
                         "n_tokens": 5, **panel(p["authors"], text, "stop"), "batch_id": "x"})
    (steer / ANSWERS_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (steer / "run.json").write_text(json.dumps({"run_id": steer.name, "model": "Qwen/Qwen3-0.6B", "status": "complete", "mode": "answers",
                                                "settings": {"from_run": str(score)}}), encoding="utf-8")
    prereg = folder / "prereg.md"
    prereg.write_text("# prereg\nthe rule: info on known papers\n", encoding="utf-8")
    return SimpleNamespace(dir=folder, papers=papers, label=label, split_df=split_df, steer=steer, score=score, prereg=prereg, grid=grid,
                           v=V, minus=MINUS, controls=CONTROLS, s2=S2_EFFECTS, z=Z_CELLS, n_steered=len(steered))


def use_split(t, monkeypatch, name: str, split_df: pd.DataFrame, card: dict | None = None):
    """Make ``split_df`` the toy's split ``name``: written as <folder>/splits/<name>/split.csv (the pipeline's
    split_file finds it there and require_split returns it with ``card``), and recorded (name and sha256 of the
    file) in the run.json of the toy steer and score runs, as the steer stage records the split it read."""
    from elm.stages.evaluate import pipeline
    f = t.dir / "splits" / name / "split.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(f, index=False)
    monkeypatch.setattr(pipeline, "require_split", lambda n, *a, **k: (split_df, card or {"name": n}))
    monkeypatch.setattr(pipeline, "split_file", lambda n: t.dir / "splits" / n / "split.csv")
    for run in (t.steer, t.score):
        c = json.loads((run / "run.json").read_text(encoding="utf-8"))
        c["settings"] = {**c.get("settings", {}), "split_tag": name, "split_sha256": sha256_file(f)}
        (run / "run.json").write_text(json.dumps(c), encoding="utf-8")
    return f


@pytest.fixture()
def toy(tmp_dir, monkeypatch):
    """The toy runs written into ``tmp_dir``; the pipeline reads the toy papers and split ("toy") instead of the
    real ones."""
    from elm.stages.evaluate import pipeline
    t = write_toy(tmp_dir)
    monkeypatch.setattr(pipeline, "load_candidate_papers", lambda: t.papers)
    use_split(t, monkeypatch, "toy", t.split_df)
    t.use_split = lambda name, split_df, card=None: use_split(t, monkeypatch, name, split_df, card)
    return t


@pytest.fixture()
def paper_rows(toy):
    """The per-paper table (tables.paper_table, the input of every other table) of the toy steer run as run ``steer/x``:
    3 null teams, seed 42, the split's author blocks."""
    papers = {p["paper_id"]: p for p in toy.papers}
    leaks = tables.leaking_papers(toy.split_df, {k: p["authors"] for k, p in papers.items()})
    labels = tables.split_labels(load_labels(toy.label), toy.split_df)
    return tables.paper_table("steer/x", load_answers(toy.steer), load_grid(toy.steer), labels,
                              dict(zip(toy.split_df["paper_id"], toy.split_df["part"])), leaks, papers, 3, 42,
                              dict(zip(toy.split_df["paper_id"], toy.split_df["block_id"])))
