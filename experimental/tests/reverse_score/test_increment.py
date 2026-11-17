"""Pilot 1's model comparison on synthetic pairs: the mirrored fit has no side bias, a feature that carries the answer
raises held-out rightness, a missing feature drops the paper, and the folds keep author blocks together."""

import math

import numpy as np
import pytest

pytest.importorskip("torch")

from experimental.reverse_score.increment import compare, features, right, usable   # noqa: E402


def _rows(n, informative_reverse, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        truth = rng.normal()
        rows.append({"paper_id": f"p{i}", "citation_bin": "0-2" if i % 2 else "513-1024", "block_id": i // 3,
                     "D_F": rng.normal(), "D_F_tok": rng.normal(), "n_gold_names": 3, "n_greedy_names": int(rng.integers(1, 6)),
                     "cut_off": "0", "D_R": (2.0 + truth if informative_reverse else rng.normal()),
                     "D_R_tok": rng.normal(), "specific": rng.normal(), "specific_tok": rng.normal()})
    return rows


def test_features_are_gold_minus_greedy():
    f = features({"D_F": "1", "D_F_tok": "0.5", "n_gold_names": "2", "n_greedy_names": "5", "cut_off": "True",
                  "D_R": "3", "D_R_tok": "", "specific": "x", "specific_tok": "1"})
    assert f["d_names"] == -3 and f["cut"] == -1.0 and math.isnan(f["D_R_tok"]) and math.isnan(f["specific"])


def test_missing_feature_drops_the_paper():
    rows = _rows(6, False)
    rows[0]["D_R"] = ""
    kept, dropped = usable(rows)
    assert dropped == 1 and len(kept) == 5


def test_an_informative_reverse_feature_raises_held_out_rightness():
    kept, _ = usable(_rows(300, True))
    t = compare(kept, 5, 1.0, 100, 11)
    assert np.mean([r["right_rev"] for r in t]) > np.mean([r["right_base"] for r in t]) + 0.2
    folds = {}
    for r in t:
        folds.setdefault(r["block_id"], set()).add(r["fold"])
    assert all(len(v) == 1 for v in folds.values())


def test_noise_features_stay_near_half_and_right_handles_ties():
    kept, _ = usable(_rows(300, False, seed=3))
    t = compare(kept, 5, 1.0, 100, 11)
    assert abs(np.mean([r["right_base"] for r in t]) - 0.5) < 0.15
    assert right(np.array([1.0, 0.0, -2.0])).tolist() == [1.0, 0.5, 0.0]
