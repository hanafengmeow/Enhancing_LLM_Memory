"""experiment.py: every key of an experiment file is required and checked; ``reading`` points the data root at the
sibling folder for the block and restores both variables after it, also when the block raises; analysis itself and an
unregistered folder are refused."""

import json
import os

import pytest
from shared_core.common.config import DATA_ROOT_ENV, EXPERIMENT_ENV, ConfigError, experiment
from shared_core.common.config import data_root as core_data_root

from analysis.common.experiment import load_experiment, reading, sibling_folder

KEYS = ("description", "step", "model", "tag", "n")


def _file(tmp_path, **change):
    exp = {"description": "d", "step": "s", "model": "qwen3-32b", "tag": "t", "n": 3, **change}
    f = tmp_path / "s_test.yaml"
    f.write_text(json.dumps({k: v for k, v in exp.items() if v is not None}), encoding="utf-8")
    return f


def test_an_experiment_file_is_read_with_its_path_recorded(tmp_path):
    exp = load_experiment(_file(tmp_path), "s", KEYS, ("n",))
    assert exp["n"] == 3 and exp["file"] == (tmp_path / "s_test.yaml").resolve()


@pytest.mark.parametrize("change", [{"n": None}, {"extra": 1}, {"step": "other"}, {"n": 0}, {"n": True}, {"tag": " "},
                                    {"model": "no-such-model"}])
def test_a_wrong_experiment_file_is_refused(tmp_path, change):
    with pytest.raises(ConfigError):
        load_experiment(_file(tmp_path, **change), "s", KEYS, ("n",))


def test_reading_moves_the_data_root_to_the_sibling_and_restores_it(data_root):
    before = (os.environ[EXPERIMENT_ENV], os.environ[DATA_ROOT_ENV])
    with reading("gen_select"):
        assert experiment() == "gen_select"
        assert core_data_root() == data_root.parent / "gen_select"
    assert (os.environ[EXPERIMENT_ENV], os.environ[DATA_ROOT_ENV]) == before


def test_reading_restores_the_variables_when_the_block_raises(data_root):
    before = (os.environ[EXPERIMENT_ENV], os.environ[DATA_ROOT_ENV])
    with pytest.raises(RuntimeError):
        with reading("gen_select"):
            raise RuntimeError("inside")
    assert (os.environ[EXPERIMENT_ENV], os.environ[DATA_ROOT_ENV]) == before


def test_reading_without_a_data_root_variable_sets_the_experiment_only(monkeypatch):
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    with reading("gen_select"):
        assert experiment() == "gen_select" and DATA_ROOT_ENV not in os.environ
    assert experiment() == "analysis" and DATA_ROOT_ENV not in os.environ


@pytest.mark.parametrize("name", ["analysis", "no_such_folder", "core"])
def test_only_another_registered_experiment_can_be_read(name):
    with pytest.raises(ConfigError):
        sibling_folder(name)


def test_a_nested_section_needs_every_key_and_no_other(tmp_path):
    from analysis.common.experiment import load_section
    exp = {"file": tmp_path / "s_test.yaml", "source": {"kind": "k", "tag": "t"}, "flat": 3}
    assert load_section(exp, "source", ("kind", "tag")) == {"kind": "k", "tag": "t"}
    with pytest.raises(ConfigError, match="s_test.yaml: source: missing keys \\['shards'\\]"):
        load_section(exp, "source", ("kind", "tag", "shards"))
    with pytest.raises(ConfigError, match="s_test.yaml: source: unknown keys \\['tag'\\]"):
        load_section(exp, "source", ("kind",))
    with pytest.raises(ConfigError, match="expected a mapping"):
        load_section(exp, "flat", ("kind",))
