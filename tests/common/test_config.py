"""Settings, models, experiment files and data paths (elm.common.config)."""

import pytest

from elm.common import config


def test_base_yaml_has_one_section_per_stage():
    cfg = config.load_config()
    for section in ("prepare", "filter", "split", "gap", "label", "vectors", "steer", "evaluation", "model", "paths"):
        assert section in cfg, section
    assert cfg["seed"] == 42
    assert cfg["split"]["source_run"].startswith("filter/")                 # a run id, not a path
    assert "fallback" not in cfg["model"]                                  # removed 2026-10-14 (never read)


def test_label_section_holds_the_thresholds_of_plan_v3():
    label = config.load_config()["label"]
    assert label == {"pass_min_orders": 3, "strong_orders": 4, "uncertain_orders": 2,
                     "tightened": {"min_orders": 4, "min_p_true": 0.5}, "floor_bin": "0-2",
                     "floor_max_pass_rate": 0.10, "letter_mass_min": 0.5, "low_mass_max_share": 0.10,
                     "recalled_min_pass_rate": 0.90, "recall_failure_threshold": 0.5}


def test_models_yaml_keys_name_the_models():
    models = config.load_models()
    for key in ("qwen3-32b", "qwen3-14b", "qwen3-8b", "qwen3-0.6b"):
        assert set(models[key]) >= {"hf_id", "openrouter_id", "thinking"} and models[key]["thinking"] is False
    assert models["qwen3-32b"]["hf_id"] == "Qwen/Qwen3-32B" and models["qwen3-32b"]["openrouter_id"] == "qwen/qwen3-32b"


@pytest.mark.real_data                      # the real layout; data/cache/filter exists already (a cache, data.md)
def test_data_folders_follow_the_layout():
    data = config.ROOT / "data"
    assert config.prepared_dir() == data / "prepared"
    assert config.runs_dir("filter") == data / "runs" / "filter"
    assert config.splits_dir() == data / "splits"
    assert config.cache_dir("filter") == data / "cache" / "filter" and config.cache_dir("filter").is_dir()


@pytest.mark.real_data
def test_the_data_root_is_the_project_unless_a_job_points_elsewhere(tmp_dir, monkeypatch):
    monkeypatch.delenv(config.DATA_ROOT_ENV, raising=False)
    assert config.data_root() == config.ROOT and config.path("data") == config.ROOT / "data"   # the laptop (the tests: conftest)
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(tmp_dir))              # a cluster job: the main clone
    data = tmp_dir.resolve() / "data"
    assert config.data_root() == tmp_dir.resolve() and config.runs_dir("filter") == data / "runs" / "filter"
    assert config.prepared_dir() == data / "prepared" and config.splits_dir() == data / "splits"
    assert config.path("external") == data / "external" and config.cache_dir("gap") == data / "cache" / "gap"
    assert config.prompt_path("mc_2option.txt") == config.ROOT / "config" / "prompts" / "mc_2option.txt"   # code:
    assert config.CONFIG_DIR == config.ROOT / "config"                  # read from the job's snapshot


def test_prompts_are_read_from_config_prompts():
    assert config.prompt_path("mc_recognition.txt") == config.ROOT / "config" / "prompts" / "mc_recognition.txt"
    assert config.read_prompt("mc_2option.txt").rstrip().endswith("Answer:")


def test_model_spec_takes_models_yaml_names_only():
    assert config.model_spec("qwen3-32b")["hf_id"] == "Qwen/Qwen3-32B"
    assert config.model_spec()["name"] == config.default_model() == "qwen3-32b"
    with pytest.raises(config.ConfigError, match="models.yaml"):
        config.model_spec("Qwen/Qwen3-32B")                                 # a Hugging Face id is not a name


def test_load_experiment_checks_keys_and_stage(tmp_dir):
    exp = config.load_experiment(config.ROOT / "config" / "experiments" / "filter_cluster_full.yaml", "filter")
    assert exp["model"] == "qwen3-32b" and exp["backend"] == "local" and exp["grid"]["n_shuffles"] == 2
    with pytest.raises(config.ConfigError, match="not 'gap'"):
        config.load_experiment(config.ROOT / "config" / "experiments" / "filter_cluster_full.yaml", "gap")
    bad = tmp_dir / "bad.yaml"
    bad.write_text("stage: filter\nmodle: qwen3-32b\n", encoding="utf-8")
    with pytest.raises(config.ConfigError, match="unknown keys"):
        config.load_experiment(bad, "filter")


def test_every_experiment_file_loads_and_every_cited_one_exists():
    """Each config/experiments/<stage>_<what>.yaml loads for the stage of its name; every experiment file the
    run sheets, the READMEs and the configs themselves cite exists; the full design's steering and vectors configs
    hold the decisions of docs/experiment_design.md (steer_full.yaml: every tune paper of split v3, the 4 aggregations
    at every layer and 6 strengths, 4 random + 1 shuffled per cell, batch 128, cell by cell; vectors_full_knr.yaml:
    the known, notsure and recalled build papers, no checks)."""
    import re
    folder = config.ROOT / "config" / "experiments"
    files = sorted(folder.glob("*.yaml"))
    assert files
    for f in files:
        assert config.load_experiment(f, f.name.split("_")[0])["stage"] == f.name.split("_")[0]
    cited = set()
    for doc in [*(config.ROOT / "docs" / "runs").glob("*.md"), *(config.ROOT / "src" / "elm" / "stages").glob("*/README.md"),
                config.ROOT / "README.md", *files]:
        cited |= set(re.findall(r"\b((?:[a-z_]+/config/experiments/)?[a-z]+_[a-z0-9_]+\.yaml)\b", doc.read_text(encoding="utf-8")))
    # a bare name is one of CAA's (config/experiments/); an experiment folder's file is cited by its path from the root,
    # <name>/config/experiments/<file>.yaml, and must exist there (the docs/runs/ sheets cite both kinds)
    missing = sorted(c for c in cited if ("/" in c and not (config.ROOT / c).is_file())
                     or ("/" not in c and c not in {f.name for f in files} and c not in ("base.yaml", "models.yaml")))
    assert not missing, f"cited experiment files that do not exist: {missing}"
    full = config.load_experiment(folder / "steer_full.yaml", "steer")
    assert full["split"] == "v3" and full["papers"] == {"parts": ["tune"], "groups": ["known", "notsure", "recalled", "unknown"], "limit": None}
    grid = full["grid"]
    assert grid["mode"] == "answers" and grid["aggregations"] == ["mean", "wmean", "median", "pca"] and grid["layers"] == "all"
    assert grid["alphas"] == "multiples" and grid["alpha_multiples"] == [1, 2, 4, 6, 8, 16] and grid["positions"] == ["p1_and_generated"]
    assert (grid["n_random_controls"], grid["n_shuffled_controls"], grid["batch_size"], grid["order"]) == (4, 1, 128, "by_cell")
    knr = config.load_experiment(folder / "vectors_full_knr.yaml", "vectors")
    assert knr["split"] == "v3" and knr["papers"] == {"groups": ["known", "notsure", "recalled"]}
    assert knr["grid"] == {"method": "c1", "aggregations": ["mean", "wmean", "median", "pca"], "checks": False}


def test_check_keys_refuses_a_misspelt_nested_key():
    """A typo inside a nested section (an experiment file's grid) used to fall back to the default silently."""
    assert config.check_keys(None, ("a",), "grid") == {}
    assert config.check_keys({"a": 1}, ("a", "b"), "grid") == {"a": 1}
    with pytest.raises(config.ConfigError, match=r"grid of x.yaml: unknown keys \['n_shuffled_control'\]"):
        config.check_keys({"n_shuffled_control": 10}, ("n_shuffled_controls", "n_random_controls"), "grid of x.yaml")
    with pytest.raises(config.ConfigError, match="expected a mapping"):
        config.check_keys([1, 2], ("a",), "keep")


def test_base_yaml_holds_the_option_rules_and_the_batching_tolerances():
    cfg = config.load_config()
    assert cfg["prepare"]["list_cap"] == 8 and cfg["prepare"]["team"] == {"reuse_cap": 3, "bin_windows": [0, 1, 2, "any"]}
    assert cfg["prepare"]["candidates"] == {"n_false_lists": 19} and cfg["filter"]["own_name_max_words"] == 6
    assert set(cfg["filter"]["measure"]) == {"batch_size", "mc_batch_size", "noise_batch_size", "noise_rerun",
                                             "mass_check_orders", "top_tokens"}
    assert cfg["batching"] == {"same_letter_min": 0.99, "letter_prob_max_diff": 0.01, "same_answer_min": 0.90,
                               "logp_per_token_max_diff": 0.05}
