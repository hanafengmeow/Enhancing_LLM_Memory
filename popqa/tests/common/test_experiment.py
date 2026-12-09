"""experiment.py: an experiment file found by path or by name, every key of its step required, and each bad value
refused before anything runs."""

import pytest

from shared_core.common.config import ConfigError

from popqa.common.experiment import EXPERIMENTS_DIR, experiment_file, load_experiment

KEYS = ("description", "step", "model", "tag", "batch_size", "max_new_tokens")
GOOD = dict(description="d", step="greedy", model="qwen3-32b", tag="g", batch_size=2, max_new_tokens=5)


def test_a_file_is_found_by_name_or_by_path(exp_file):
    assert experiment_file("greedy_all.yaml") == EXPERIMENTS_DIR / "greedy_all.yaml"
    f = exp_file("x.yaml", GOOD)
    assert experiment_file(f) == f.resolve()
    with pytest.raises(ConfigError, match="no experiment file"):
        experiment_file("no_such.yaml")


def test_a_good_file_loads_with_its_path(exp_file):
    exp = load_experiment(exp_file("x.yaml", GOOD), "greedy", KEYS, ("batch_size", "max_new_tokens"))
    assert {k: exp[k] for k in KEYS} == GOOD and exp["file"].name == "x.yaml"


@pytest.mark.parametrize("change,match", [({"batch_size": 0}, "at least 1"), ({"batch_size": True}, "at least 1"),
                                          ({"batch_size": 2.5}, "at least 1"), ({"step": "answer"}, "this is the"),
                                          ({"tag": ""}, "non-empty"), ({"description": None}, "non-empty"),
                                          ({"model": "gpt"}, "unknown model"), ({"other": 1}, "unknown keys")])
def test_a_bad_value_is_refused(exp_file, change, match):
    with pytest.raises(ConfigError, match=match):
        load_experiment(exp_file("x.yaml", {**GOOD, **change}), "greedy", KEYS, ("batch_size", "max_new_tokens"))


def test_a_missing_key_is_refused(exp_file):
    f = exp_file("x.yaml", {k: v for k, v in GOOD.items() if k != "tag"})
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(f, "greedy", KEYS, ("batch_size", "max_new_tokens"))
