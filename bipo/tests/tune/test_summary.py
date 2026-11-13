"""The summary on hand-made answers: the effect is the per-paper difference against the baseline, per group and over
all; rescued and lost papers and their levels; how many controls of the same strength reach a vector's effect."""

import pandas as pd
import pytest

from bipo.tune.settings import Setting
from bipo.tune.summary import summarize

PAPERS = [("a", "known", 1), ("b", "known", 2), ("c", "known", 3), ("d", "unknown", 4)]


def rows(setting, ms, levels=None):
    levels = levels or [None] * 4
    return [{"setting": setting, "paper_id": p, "group": g, "block_id": b, "m": m, "m_strict": m, "h": 1, "hr2": 0.5,
             "info": 0.5, "n_names": 2, "best_level": lv} for (p, g, b), m, lv in zip(PAPERS, ms, levels)]


def test_effects_rescues_and_controls_by_hand():
    df = pd.DataFrame(rows("baseline", [0, 1, 0, 0]) + rows("bipo-ep5-m1", [1, 1, 2, 0], [4, 1, 1, None])
                      + rows("random-s1-m1", [0, 0, 0, 1]) + rows("random-s2-m1", [1, 1, 1, 0]))
    settings = [Setting("baseline"), Setting("bipo", epoch=5, multiplier=1),
                Setting("random", multiplier=1, seed=1), Setting("random", multiplier=1, seed=2)]
    s = summarize(df, settings).set_index(["setting", "group"])
    known = s.loc[("bipo-ep5-m1", "known")]
    assert known["n"] == 3 and known["effect_m"] == pytest.approx(1.0)              # (1 + 0 + 2) / 3
    assert (known["rescued"], known["lost"], known["rescued_l4"], known["rescued_l1"]) == (2, 0, 1, 1)
    assert s.loc[("bipo-ep5-m1", "all"), "effect_m"] == pytest.approx(0.75)
    assert s.loc[("random-s2-m1", "known"), "effect_m"] == pytest.approx(2 / 3)
    assert known["controls_above"] == 0 and known["max_control_effect_m"] == pytest.approx(2 / 3)
    assert s.loc[("random-s1-m1", "known"), "lost"] == 1 and pd.isna(s.loc[("random-s1-m1", "known"), "controls_above"])
    assert known["ci_low_m"] <= known["effect_m"] <= known["ci_high_m"] and 0 < known["p_m"] <= 1


def test_blocks_are_the_unit_and_controls_are_those_of_the_same_strength():
    """Four papers of one author block each gain 1, four single papers gain 0: per block every sign flip gives the
    same |mean|, so p = 1 (per paper it would be small). A control of another strength with a larger effect does not
    count against the vector."""
    papers = [(f"p{i}", "known", 7 if i < 4 else 10 + i) for i in range(8)]

    def make(setting, ms):
        return [{"setting": setting, "paper_id": p, "group": g, "block_id": b, "m": m, "m_strict": m, "h": 1, "hr2": 0.5,
                 "info": 0.5, "n_names": 2, "best_level": None} for (p, g, b), m in zip(papers, ms)]
    df = pd.DataFrame(make("baseline", [0] * 8) + make("bipo-ep5-m1", [1, 1, 1, 1, 0, 0, 0, 0])
                      + make("random-s1-m1", [0] * 8) + make("random-s1-m2", [1] * 8))
    settings = [Setting("baseline"), Setting("bipo", epoch=5, multiplier=1), Setting("random", multiplier=1, seed=1),
                Setting("random", multiplier=2, seed=1)]
    row = summarize(df, settings).set_index(["setting", "group"]).loc[("bipo-ep5-m1", "known")]
    assert row["effect_m"] == pytest.approx(0.5) and row["p_m"] == 1.0
    assert row["controls_above"] == 0 and row["max_control_effect_m"] == 0.0
