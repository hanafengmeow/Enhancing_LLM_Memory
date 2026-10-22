"""The rescued and lost papers (elm.stages.evaluate.rescues): a 4-paper example by hand (two rescued, at L1 and at L4,
one lost, one unchanged), the best level, and the table on the toy run."""

import pandas as pd
import pytest

from elm.stages.evaluate import rescues
from elm.stages.evaluate.results import PAPER_TABLE_COLUMNS, RESCUE_COLUMNS
from elm.stages.steer.results import BASELINE

AUTHORS = {"p1": ["Phillip Shaver", "Bo Lind"], "p2": ["Ann Adams", "Bob Brown"], "p3": ["Cy Clark"], "p4": ["Di Dunn", "Ed Earl"]}
#          paper, baseline m, pushed m, the pushed answer
CASES = [("p1", 0, 1, "P. Shaver; Zed Q"),            # rescued on the initial only (L4)
         ("p2", 0, 2, "Ann Adams; Bob Brown"),        # rescued, exact (L1)
         ("p3", 1, 0, "Nobody Here"),                 # lost
         ("p4", 2, 2, "Di Dunn; Ed Earl")]            # unchanged
V = "real-c1-mean-L4-a0.1-p1gen-plus"


def _papers() -> pd.DataFrame:
    rows = []
    for pid, base, pushed, _ in CASES:
        for sid, kind, m in ((BASELINE, "baseline", base), (V, "real", pushed)):
            rows.append({"run": "steer/x", "paper_id": pid, "setting_id": sid, "kind": kind, "sign": 1 if kind == "real" else 0,
                         "group": "known", "citation_bin": "0-2", "block_id": 0, "recall_level": "R0", "mc_team_outcome": "strong",
                         "first_author_full_name": 1, "leaks": pid == "p4", "m": m, "d_m": float("nan") if sid == BASELINE else pushed - base})
    return pd.DataFrame(rows).reindex(columns=list(PAPER_TABLE_COLUMNS))


def _answers() -> dict[str, pd.DataFrame]:
    rows = [{"paper_id": pid, "setting_id": V, "generated_text": text, "finish_reason": "stop"} for pid, _, _, text in CASES]
    rows += [{"paper_id": pid, "setting_id": BASELINE, "generated_text": "", "finish_reason": "stop"} for pid, _, _, _ in CASES]
    return {"steer/x": pd.DataFrame(rows)}


def test_four_papers_two_rescued_one_lost():
    t = rescues.rescues_table(_papers(), _answers(), AUTHORS, "all")
    assert tuple(t.columns) == RESCUE_COLUMNS and set(t["setting_id"]) == {V}                      # never the baseline
    known = t[t["group"] == "known"].iloc[0]
    assert (known["n"], known["n_rescued"], known["n_lost"], known["net_m"]) == (4, 2, 1, 2.0)      # +1 +2 -1 +0
    assert known[["rescued_L1", "rescued_L2", "rescued_L3", "rescued_L4"]].tolist() == [1, 0, 0, 1]
    assert set(t["group"]) == {"all", "known", "known:strong", "known:R0", "known:full_name"}
    no_leak = rescues.rescues_table(_papers(), _answers(), AUTHORS, "no_leak")
    assert no_leak[no_leak["group"] == "known"].iloc[0]["n"] == 3                                  # p4 leaks
    with pytest.raises(ValueError, match="no stored answer"):
        rescues.rescues_table(_papers(), {"steer/x": _answers()["steer/x"].iloc[:1]}, AUTHORS, "all")


def test_best_level_rounds_the_swapped_components_up_to_l4():
    assert rescues.best_level([4.0, 1.0]) == 1 and rescues.best_level([3.5]) == 4 and rescues.best_level([2.0, 3.0]) == 2
    assert rescues.best_level([]) is None


def test_the_table_on_the_toy_run(toy, paper_rows):
    """v names the true authors of 7 of the 8 known papers exactly (rescued at L1), the controls name one true author of
    every fourth paper, -v (a refusal) rescues nothing and loses the recalled papers' names."""
    answers = {"steer/x": pd.read_json(toy.steer / "answers.jsonl", lines=True, dtype={"paper_id": str})}
    t = rescues.rescues_table(paper_rows, answers, {p["paper_id"]: p["authors"] for p in toy.papers}, "all")
    k = t[(t["group"] == "known")].set_index("setting_id")
    assert k.loc[toy.v.setting_id, ["n", "n_rescued", "n_lost", "rescued_L1", "rescued_L4", "net_m"]].tolist() == [8, 7, 0, 7, 0, 14.0]
    assert (k.loc[[c.setting_id for c in toy.controls], "n_rescued"] == 2).all()                   # p04 and p08 of the 8 known
    assert k.loc[toy.minus.setting_id, "n_rescued"] == 0
    r = t[(t["group"] == "recalled")].set_index("setting_id")
    assert r.loc[toy.minus.setting_id, "n_lost"] == 2 and r.loc[toy.v.setting_id, "n_lost"] == 0
    assert (t["rescued_L1"] + t["rescued_L2"] + t["rescued_L3"] + t["rescued_L4"] == t["n_rescued"]).all()
