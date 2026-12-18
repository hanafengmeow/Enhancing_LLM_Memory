"""The experiment-file checks the answer and the greedy steps share (common/experiment_files.py): a file found by path or
by name, every key required and none other, the step, whole counts of at least 1, the input file list, the text
fields and the model key."""

import json

import pytest

from shared_core.common.config import ConfigError

from starts_choice.common.experiment_files import (EXPERIMENTS_DIR, check_counts, check_papers_text_model, experiment_file,
                                                   read_experiment)

KEYS = ("description", "step", "model", "tag", "papers", "batch_size")
GOOD = dict(description="d", step="greedy", model="qwen3-32b", tag="t", papers=["a.jsonl"], batch_size=4)


def _file(tmp_path, **change):
    f = tmp_path / "greedy_t.yaml"
    f.write_text(json.dumps({**GOOD, **change}), encoding="utf-8")
    return f


def test_a_file_is_found_by_path_or_by_name_in_the_experiments_folder(tmp_path):
    f = _file(tmp_path)
    assert experiment_file(f) == f.resolve() and experiment_file(str(f)) == f.resolve()
    assert experiment_file("answer_starts_all_v3.yaml") == EXPERIMENTS_DIR / "answer_starts_all_v3.yaml"
    assert EXPERIMENTS_DIR.parent.parent.name == "starts_choice"
    with pytest.raises(ConfigError, match="no experiment file nope.yaml"):
        experiment_file("nope.yaml")


def test_read_experiment_returns_the_keys_and_the_file(tmp_path):
    exp, file = read_experiment(_file(tmp_path), KEYS, "greedy")
    assert exp == GOOD and file.name == "greedy_t.yaml"
    check_counts(exp, file, ("batch_size",))
    check_papers_text_model(exp, file)


@pytest.mark.parametrize("change, drop, match", [
    ({"extra": 1}, (), "extra"), ({}, ("tag",), r"missing keys \['tag'\]"), ({"step": "answer"}, (), "this is the 'greedy' step")])
def test_read_experiment_refuses(tmp_path, change, drop, match):
    f = tmp_path / "x.yaml"
    f.write_text(json.dumps({k: v for k, v in {**GOOD, **change}.items() if k not in drop}), encoding="utf-8")
    with pytest.raises(ConfigError, match=match):
        read_experiment(f, KEYS, "greedy")


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "4", None])
def test_a_count_must_be_a_whole_number_of_at_least_one(tmp_path, value):
    with pytest.raises(ConfigError, match="batch_size must be a whole number, at least 1"):
        check_counts({**GOOD, "batch_size": value}, tmp_path / "x.yaml", ("batch_size",))


@pytest.mark.parametrize("change, match", [
    ({"papers": []}, "papers must be a list"), ({"papers": "a.jsonl"}, "papers must be a list"),
    ({"papers": ["a.jsonl", "a.jsonl"]}, "papers must be a list"), ({"papers": [" "]}, "papers must be a list"),
    ({"description": ""}, "description must be non-empty text"), ({"tag": 3}, "tag must be non-empty text"),
    ({"model": "no-such-model"}, "no-such-model")])
def test_papers_text_and_model_are_checked(tmp_path, change, match):
    with pytest.raises(ConfigError, match=match):
        check_papers_text_model({**GOOD, **change}, tmp_path / "x.yaml")
