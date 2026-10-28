"""The best match level of a rescued paper (from tests/stages/evaluate/test_rescues.py; the rescued/lost masks: shared_core.stats.rescues)."""

from shared_core.stats import rescues


def test_best_level_rounds_the_swapped_components_up_to_l4():
    assert rescues.best_level([4.0, 1.0]) == 1 and rescues.best_level([3.5]) == 4 and rescues.best_level([2.0, 3.0]) == 2
    assert rescues.best_level([]) is None


def test_rescued_and_lost_masks():
    from shared_core.stats.rescues import rescued_lost
    r, lost = rescued_lost([0, 0, 2, 1], [1, 0, 0, 1])
    assert r.tolist() == [True, False, False, False] and lost.tolist() == [False, False, True, False]
    r, lost = rescued_lost([0, float("nan"), 1], [float("nan"), 2, float("nan")])   # a paper without an answer
    assert not r.any() and not lost.any()                                            # is neither rescued nor lost
