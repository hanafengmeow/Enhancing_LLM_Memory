"""sources/__init__.py: every kind is registered under its module's KIND with the four names a source module holds;
the steering kinds say that they hand over their own baseline and which part of the split their runs hold, the
forced-starts kinds neither."""

from analysis.score.sources import SOURCES, has_own_baseline, only_part

STEERING, STARTS = ("bipo_answers", "caa_answers"), ("starts_lists", "starts_names")


def test_every_kind_is_registered_under_its_module_s_name():
    assert set(SOURCES) >= {*STEERING, *STARTS}
    for kind, module in SOURCES.items():
        assert module.KIND == kind and isinstance(module.KEYS, tuple) and len(set(module.KEYS)) == len(module.KEYS)
        assert callable(module.check_section) and callable(module.load)


def test_a_steering_kind_has_its_own_baseline_and_holds_the_test_part():
    """bipo_answers and caa_answers: the unpushed answers of the same run are the baseline (same_run), and the run
    answered the test part of split v3 alone. The forced-starts kinds read every paper and have no unpushed setting."""
    assert [(has_own_baseline(k), only_part(k)) for k in STEERING] == [(True, "test")] * 2
    assert [(has_own_baseline(k), only_part(k)) for k in STARTS] == [(False, None)] * 2
