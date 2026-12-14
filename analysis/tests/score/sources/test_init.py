"""sources/__init__.py: every kind is registered under its module's KIND with the five names a source module holds;
the steering kinds say that they hand over their own baseline and which part of the split their runs hold, the
forced-starts kinds neither; every kind states its own final-answer rule, and only starts_names names a reader."""

from analysis.score.answers import NO_READER
from analysis.score.sources import SOURCES, final_answer_rule, has_own_baseline, only_part

STEERING, STARTS = ("bipo_answers", "caa_answers"), ("starts_lists", "starts_names")


def test_every_kind_is_registered_under_its_module_s_name():
    assert set(SOURCES) >= {*STEERING, *STARTS}
    for kind, module in SOURCES.items():
        assert module.KIND == kind and isinstance(module.KEYS, tuple) and len(set(module.KEYS)) == len(module.KEYS)
        assert callable(module.check_section) and callable(module.load)
        assert isinstance(module.FINAL_ANSWER, str) and module.FINAL_ANSWER.strip()      # stated by the module: no default


def test_a_steering_kind_has_its_own_baseline_and_holds_the_test_part():
    """bipo_answers and caa_answers: the unpushed answers of the same run are the baseline (same_run), and the run
    answered the test part of split v3 alone. The forced-starts kinds read every paper and have no unpushed setting."""
    assert [(has_own_baseline(k), only_part(k)) for k in STEERING] == [(True, "test")] * 2
    assert [(has_own_baseline(k), only_part(k)) for k in STARTS] == [(False, None)] * 2


def test_every_kind_states_its_final_answer_rule_and_only_the_names_question_names_a_reader():
    """starts_names is the one kind whose replies a reader labels (final_answer): its rule names the label and the
    readers' scope. Every other kind reads each answer as written and says so, word for word; gen_select_names adds
    what happens to a reply that is neither numbers nor "none"."""
    assert NO_READER == "no reader: every answer is read as written"
    rules = {kind: final_answer_rule(kind) for kind in SOURCES}
    assert rules == {kind: module.FINAL_ANSWER for kind, module in SOURCES.items()}
    assert rules["starts_names"].startswith("decided by a reader's label (final_answer), never by a rule; scope: ")
    assert rules["gen_select_names"] == f"{NO_READER} (a reply that is neither numbers nor 'none' is scored as written)"
    assert {kind for kind, rule in rules.items() if rule == NO_READER} == set(SOURCES) - {"starts_names", "gen_select_names"}
    assert [kind for kind, rule in rules.items() if "reader's label" in rule] == ["starts_names"]
