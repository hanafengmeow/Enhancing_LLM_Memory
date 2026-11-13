"""The settings of a tune run: the plan's order and ids, "best" resolved, the pushes' lengths shared per strength, the
random directions those of shared_core (the same as CAA's controls)."""

import pytest

torch = pytest.importorskip("torch")
from shared_core.stats.directions import random_direction  # noqa: E402

from bipo.tune.settings import BASELINE, Setting, plan, push, resolve_epochs  # noqa: E402


def test_plan_has_the_baseline_then_per_strength_vectors_and_controls():
    p = plan([7, 10, 20], [0.5, 1, 2], 4)
    assert len(p) == 1 + 3 * 3 + 3 * 4 and p[0].id == BASELINE
    assert [s.id for s in p[1:8]] == ["bipo-ep7-m0.5", "bipo-ep10-m0.5", "bipo-ep20-m0.5", "random-s1-m0.5",
                                      "random-s2-m0.5", "random-s3-m0.5", "random-s4-m0.5"]
    assert len({s.id for s in p}) == len(p)


def test_best_is_the_train_run_s_best_epoch_and_repeats_drop():
    assert resolve_epochs(["best", 10, 20], 7, 20) == [7, 10, 20]
    assert resolve_epochs(["best", 10, 20], 10, 20) == [10, 20]
    with pytest.raises(ValueError):
        resolve_epochs([21], 3, 20)


def test_pushes_share_the_length_of_their_strength():
    vectors = {7: torch.tensor([3.0, 4.0, 0.0]), 20: torch.tensor([0.0, 0.0, 2.0])}
    reference = float(vectors[20].norm())                       # 2.0
    d7, a7 = push(Setting("bipo", epoch=7, multiplier=1.5), vectors, reference, 1, 2)
    assert torch.allclose(d7, torch.tensor([0.6, 0.8, 0.0])) and a7 == pytest.approx(3.0)
    dr, ar = push(Setting("random", multiplier=1.5, seed=3), vectors, reference, 1, 2)
    assert torch.equal(dr, random_direction(3, 2, 3)[1]) and ar == pytest.approx(3.0)
    assert push(Setting(BASELINE), vectors, reference, 1, 2) is None
