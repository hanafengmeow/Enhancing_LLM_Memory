"""The test rule of a steer run (elm.stages.steer.held_out): check_test_settings alone and through run_steer; the
other refusals of a whole test run, check_test_part and finished_test_runs, are tested through run_steer in
test_pipeline.py and test_merge.py."""

import pytest

from elm.common.config import ConfigError
from elm.stages.steer import held_out, pipeline
from elm.stages.steer.settings import Setting, expand_grid

from .test_pipeline import _steer_run


def test_the_test_rule_counts_the_settings_the_grid_expands_to():
    """Gemini audit PE-3 (2026-11-30): a test run that continues another run (``from_run``) names one setting, but
    grid.positions crosses it with every position named: two real +v settings would run on the test part, one of
    them under an id the "never twice" check never looked up; a single other position runs only that other id.
    After expand_grid, exactly the named +v setting must remain (its -v and the cell's controls may run)."""
    v = Setting("real", "c1", "mean", 0, 1, 0.5, "p1_and_generated", 1)
    named = {"settings": [v.setting_id]}
    def expanded(grid):
        return expand_grid(grid, 4, None, [v])
    held_out.check_test_settings(["test"], named, expanded(named))                                      # one, the named one
    held_out.check_test_settings(["test"], {**named, "signs": [1, -1]}, expanded({**named, "signs": [1, -1]}))   # +v and its -v
    for extra in ({"positions": ["p1_and_generated", "all"]}, {"positions": ["all"]}):
        grid = {**named, **extra}
        assert len({s.setting_id for s in expanded(grid) if s.is_eligible}) == len(extra["positions"])
        with pytest.raises(ConfigError, match="exactly the one real \\+v setting"):
            held_out.check_test_settings(["test"], grid, expanded(grid))
        held_out.check_test_settings(["tune"], grid, expanded(grid))                                    # the tune part: no rule


@pytest.mark.parametrize("positions", [["p1_and_generated", "all"], ["all"]])
def test_run_steer_refuses_a_test_run_whose_grid_expands_past_the_named_setting(toy, monkeypatch, positions):
    """PE-3 through run_steer (code-review of 7957af0..415c8aa: deleting the pipeline's call passed every test): a test
    run continuing a tune run names its one setting, grid.positions adds another position; refused before the model
    is loaded. Without positions the run passes the rule and stops later, at the toy split's empty test part."""
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the model must not be loaded"))
    v = Setting("real", "c1", "mean", 0, 1, 0.5, "p1_and_generated", 1)
    tune = _steer_run(toy.dir / "tune_run", toy, settings=[v.to_dict()])
    def run(extra):
        return pipeline.run_steer("answers", [str(toy.vectors)], model="qwen3-0.6b", split_tag="toy", from_run=str(tune),
                                  papers={"parts": ["test"], "groups": ["known"]},
                                  grid={"settings": [v.setting_id], "keep": {"metric": "info"}, **extra})
    with pytest.raises(ConfigError, match="exactly the one real \\+v setting"):
        run({"positions": positions})
    with pytest.raises(ConfigError, match="no paper in parts"):
        run({})
