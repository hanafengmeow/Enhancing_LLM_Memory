"""Settings, models, experiment files and data paths (shared_core.common.config)."""

import pytest

from shared_core.common import config  # noqa: E402
from shared_core.common.config import registered_experiments   # the real reader (the conftest patches config's name)


def test_base_yaml_holds_the_sections_the_copied_code_reads():
    """The core's base.yaml keeps only the sections of config/base.yaml its copied code reads, same names and values."""
    cfg = config.load_config()
    assert set(cfg) == {"seed", "paths", "model", "evaluation", "prepare", "filter", "evaluate", "offsite"}
    assert cfg["seed"] == 42 and cfg["paths"] == {"data": "data"}
    assert cfg["model"] == {"default": "qwen3-32b", "dtype": "bfloat16", "max_new_tokens": 96}
    assert "fallback" not in cfg["model"]                                  # removed 2026-10-14 (never read)
    assert cfg["evaluate"] == {"n_permutations": 10000, "n_bootstrap": 2000, "ci_level": 0.95}
    assert cfg["offsite"]["repo"] == "hanafeng/elm-data"                    # the same dataset as CAA's backup


def test_models_yaml_keys_name_the_models():
    models = config.load_models()
    for key in ("qwen3-32b", "qwen3-14b", "qwen3-8b", "qwen3-0.6b"):
        assert set(models[key]) >= {"hf_id", "openrouter_id", "thinking"} and models[key]["thinking"] is False
    assert models["qwen3-32b"]["hf_id"] == "Qwen/Qwen3-32B" and models["qwen3-32b"]["openrouter_id"] == "qwen/qwen3-32b"


def test_prompts_are_read_from_config_prompts():
    assert config.ROOT.name == "core"
    assert config.prompt_path("mc_recognition.txt") == config.ROOT / "config" / "prompts" / "mc_recognition.txt"
    assert "Who are the authors of the paper titled '{title}'" in config.read_prompt("open_question.json")


def test_model_spec_takes_models_yaml_names_only():
    assert config.model_spec("qwen3-32b")["hf_id"] == "Qwen/Qwen3-32B"
    assert config.model_spec()["name"] == config.default_model() == "qwen3-32b"
    with pytest.raises(config.ConfigError, match="models.yaml"):
        config.model_spec("Qwen/Qwen3-32B")                                 # a Hugging Face id is not a name


def test_check_keys_refuses_a_misspelt_nested_key():
    """A typo inside a nested section (an experiment file's grid) used to fall back to the default silently."""
    assert config.check_keys(None, ("a",), "grid") == {}
    assert config.check_keys({"a": 1}, ("a", "b"), "grid") == {"a": 1}
    with pytest.raises(config.ConfigError, match=r"grid of x.yaml: unknown keys \['n_shuffled_control'\]"):
        config.check_keys({"n_shuffled_control": 10}, ("n_shuffled_controls", "n_random_controls"), "grid of x.yaml")
    with pytest.raises(config.ConfigError, match="expected a mapping"):
        config.check_keys([1, 2], ("a",), "keep")


def test_base_yaml_holds_the_list_cap_and_the_own_name_rule():
    cfg = config.load_config()
    assert cfg["prepare"] == {"list_cap": 8} and cfg["filter"] == {"own_name_max_words": 6}
    assert cfg["evaluation"] == {"match_level_threshold": 4}


def test_the_registry_is_read_line_by_line_with_its_comments(tmp_dir, monkeypatch):
    reg = tmp_dir / "experiments.txt"
    reg.write_text("# header\n\ngen_select gen-select, the teammate's method (user, 2026-10-27)  # note\nbipo BiPO\n",
                   encoding="utf-8")
    monkeypatch.setattr(config, "REGISTRY", reg)
    assert registered_experiments() == {"gen_select": "gen-select, the teammate's method (user, 2026-10-27)",
                                               "bipo": "BiPO"}
    reg.write_text("# no folder yet\n", encoding="utf-8")
    assert registered_experiments() == {}


def test_use_experiment_refuses_an_unregistered_or_missing_folder(tmp_dir, monkeypatch):
    monkeypatch.setattr(config, "REPO", tmp_dir)
    with pytest.raises(config.ConfigError, match="not in experiments.txt"):
        config.use_experiment("not_registered")
    with pytest.raises(config.ConfigError, match="no experiment folder"):
        config.use_experiment("core_test_experiment")    # registered by the conftest, no folder under tmp_dir
    (tmp_dir / "core_test_experiment" / "src" / "core_test_experiment").mkdir(parents=True)
    monkeypatch.setenv(config.EXPERIMENT_ENV, "")
    config.use_experiment("core_test_experiment")
    assert config.experiment() == "core_test_experiment"


def test_experiment_refuses_when_no_folder_was_named(monkeypatch):
    monkeypatch.delenv(config.EXPERIMENT_ENV)
    with pytest.raises(config.ConfigError, match="use_experiment"):
        config.experiment()
    monkeypatch.delenv(config.DATA_ROOT_ENV)
    with pytest.raises(config.ConfigError, match="use_experiment"):
        config.data_root()
