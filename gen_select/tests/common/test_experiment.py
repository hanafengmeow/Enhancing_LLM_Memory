"""experiment.py: an experiment file is refused for a missing key, an unknown key, another step, a number that is
not an integer of at least 1, an unknown model, and a null or empty tag; a valid one loads with its absolute path."""

import json

import pytest

from gen_select.common.experiment import load_experiment
from shared_core.common.config import ConfigError

KEYS = ("description", "step", "model", "tag", "papers", "batch_size", "max_new_tokens")
GOOD = dict(description="d", step="greedy", model="qwen3-32b", tag="t", papers="papers_9108.csv", batch_size=2,
            max_new_tokens=6)


def _file(tmp_path, exp):
    f = tmp_path / "x.yaml"
    f.write_text(json.dumps(exp), encoding="utf-8")                      # JSON is YAML
    return f


@pytest.mark.parametrize("change", [
    {"batch_size": None},                    # missing (removed below)
    {"temperature": 0.7},                    # a key of another step
    {"step": "sample"},                      # another step
    {"batch_size": 0}, {"max_new_tokens": "96"}, {"batch_size": True},
    {"model": "Qwen/Qwen3-32B"},             # a Hugging Face id, not a key of models.yaml
    {"tag": None}, {"tag": " "},
])
def test_a_wrong_experiment_file_is_refused(tmp_path, change):
    exp = {**GOOD, **change}
    if change == {"batch_size": None}:
        del exp["batch_size"]
    with pytest.raises(ConfigError):
        load_experiment(_file(tmp_path, exp), "greedy", KEYS, ("batch_size", "max_new_tokens"))


def test_a_valid_experiment_file_loads_with_its_absolute_path(tmp_path):
    exp = load_experiment(_file(tmp_path, GOOD), "greedy", KEYS, ("batch_size", "max_new_tokens"))
    assert exp["file"].is_absolute() and exp["batch_size"] == 2
