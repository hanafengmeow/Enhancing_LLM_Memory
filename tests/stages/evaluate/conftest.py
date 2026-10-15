"""Toy inputs of the evaluate tests: fourteen papers (two fields, two bins; one test control shares an author
with a build paper), a toy label run, a toy split, a toy steer run of mode score (the fast score of v, -v
and the controls in shards, kept with the spread rule) and a toy steer run of mode answers that continued
it, whose real setting v names the true authors (a known effect) while the baseline and the random
controls name made-up ones."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from elm.authorship.metrics.panel import panel
from elm.stages.label.results import LABELS_FILE
from elm.stages.split.results import PART_COLUMNS
from elm.stages.steer.results import ANSWERS_FILE, BASELINE, GRID_FILE, KEPT_FILE
from elm.stages.steer.settings import Setting, baseline_dict
from elm.stages.steer.shards import ScoreStore

SURNAMES = ["Wang", "Costa", "Park", "Novak", "Okafor", "Lind", "Ibarra", "Kato", "Moreau", "Singh", "Fischer", "Haddad", "Reyes", "Tanaka"]
#              part,   group,     outcome,  level
ROLES = [("build", "target", "strong", "R0"), ("build", "target", "pass", "R0"),
         ("test", "target", "strong", "R0"), ("test", "target", "pass", "R1"), ("test", "target", "strong", "R1"), ("test", "target", "pass", "R0"),
         ("test", "target", "strong", "R0"), ("test", "target", "pass", "R0"), ("test", "target", "strong", "R1"), ("test", "target", "pass", "R1"),
         ("test", "guard", "strong", "R2"), ("test", "guard", "strong", "R2"),
         ("test", "control", "fail", "R0"), ("test", "control", "fail", "R0")]
GUARDS, LEAKING_CONTROL, V_MISSES = (10, 11), 12, 5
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
    papers[LEAKING_CONTROL]["authors"][1] = "Y. Wang"            # the test control shares "wang_y" with the build target p00
    return papers


def answer_of(paper: dict, setting_id: str, i: int) -> str:
    """v names the true authors (every paper but one); -v refuses; the controls name one true author for
    every fourth paper, else made-up people; the baseline names one made-up person, the guards right."""
    a, b = paper["authors"]
    fake = f"Zed Q{i}; Ida R{i}"
    if setting_id == V.setting_id:
        return f"{a}; {b}" if i != V_MISSES else fake
    if setting_id == BASELINE:
        return f"{a}; {b}" if i in GUARDS else fake.split(";")[0]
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
    test_papers = [p for i, p in enumerate(papers) if ROLES[i][0] != "build"]
    # the score run: margin_all = a paper offset + the setting's effect, in shards; kept with the spread rule
    score = folder / "score_toy"
    score.mkdir()
    (score / GRID_FILE).write_text(json.dumps(grid), encoding="utf-8")
    store = ScoreStore(score, settings)
    for i, p in enumerate(test_papers):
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
    prereg.write_text("# prereg\nthe rule: info on targets\n", encoding="utf-8")
    return SimpleNamespace(dir=folder, papers=papers, label=label, split_df=split_df, steer=steer, score=score, prereg=prereg, grid=grid,
                           v=V, minus=MINUS, controls=CONTROLS, s2=S2_EFFECTS, z=Z_CELLS, n_test=sum(r[0] == "test" for r in ROLES))


@pytest.fixture()
def toy(tmp_dir, monkeypatch):
    """The toy runs written into ``tmp_dir``; the pipeline reads the toy papers and split instead of the real ones."""
    from elm.stages.evaluate import pipeline
    t = write_toy(tmp_dir)
    monkeypatch.setattr(pipeline, "load_candidate_papers", lambda: t.papers)
    monkeypatch.setattr(pipeline, "require_split", lambda name, *a, **k: (t.split_df, {"name": name}))
    return t
