"""Settings and project paths.

Settings come from config/base.yaml (one section per stage) and config/models.yaml (one entry per
model). Every path is relative to the project root (the folder that holds config/, data/ and src/),
so the same code runs on the laptop and on the cluster.

Data layout (see data/README.md):

    data/external/                  the old team's release files (read only)
    data/prepared/                  Step 0 output: the papers and their MC questions
    data/splits/<name>/             split.csv + card.json
    data/runs/<stage>/<run_id>/     every result (vector runs: data/runs/vectors/<method>/<run_id>/)
    data/cache/<stage>/             resume caches (deletable, never a result)
    data/INDEX.md                   one line per run
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "config"
BASE_FILE = "base.yaml"
MODELS_FILE = "models.yaml"

# The keys an experiment file may have (config/experiments/README.md explains them); each is read by a script
# (cli.options) or by load_experiment itself (description, stage).
EXPERIMENT_KEYS = ("description", "stage", "model", "tag", "backend", "split", "papers", "grid",
                   # plan v3 (2026-10-14): runs named by id, lists of vectors runs, continued screens
                   "filter_run", "label_run", "vectors_runs", "from_run", "steer_runs", "prereg",
                   # the analysis stage (2026-10-15): a second filter run compared with filter_run
                   "compare_run")


class ConfigError(ValueError):
    """A setting names something that does not exist (an unknown model, a wrong experiment file)."""


@lru_cache(maxsize=1)
def load_config() -> dict:
    """config/base.yaml."""
    with open(CONFIG_DIR / BASE_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def load_models() -> dict:
    """config/models.yaml: ``{model name: {"hf_id", "openrouter_id", "thinking"}}``."""
    with open(CONFIG_DIR / MODELS_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def default_model() -> str:
    """The model used when none is named: base.yaml -> model.default (a key of models.yaml)."""
    return load_config()["model"]["default"]


def model_spec(name: str | None = None) -> dict:
    """The models.yaml entry of a model name such as ``qwen3-32b`` (default: ``default_model()``),
    with ``name`` added. Model names on the command line are these keys, never Hugging Face ids."""
    name = name or default_model()
    models = load_models()
    if name not in models:
        raise ConfigError(f"unknown model {name!r}: use a key of config/models.yaml ({', '.join(models)})")
    return {"name": name, **models[name]}


def load_experiment(file: str | Path, stage: str) -> dict:
    """An experiment file (config/experiments/<stage>_<what>.yaml), checked: known keys, this stage."""
    file = Path(file)
    with open(file if file.is_absolute() or file.exists() else ROOT / file, encoding="utf-8") as f:
        exp = yaml.safe_load(f) or {}
    unknown = sorted(set(exp) - set(EXPERIMENT_KEYS))
    if unknown:
        raise ConfigError(f"{file}: unknown keys {unknown}; allowed: {', '.join(EXPERIMENT_KEYS)}")
    if exp.get("stage") != stage:
        raise ConfigError(f"{file} is an experiment of stage {exp.get('stage')!r}, not {stage!r}")
    return exp


def check_keys(section: dict | None, allowed, where: str) -> dict:
    """``section`` (``{}`` for None) when every key is one of ``allowed``; else ConfigError naming the unknown keys.
    Every reader of a nested section (an experiment file's ``grid``, ``keep``, ``proxy``, ``papers``) calls it with
    the keys it reads, so a misspelt key is refused instead of silently falling back to a default."""
    section = section or {}
    if not isinstance(section, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(section).__name__}")
    unknown = sorted(set(section) - set(allowed))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}; allowed: {', '.join(sorted(allowed))}")
    return section


def check_experiment(experiment: str | Path | None, stage: str, sections: dict) -> dict:
    """The experiment file (if any), loaded for ``stage`` and checked level by level before anything else runs:
    ``sections`` maps a section (None = the top level, "papers", "grid", ...) to the keys the stage reads there
    (check_keys; ConfigError names the unknown keys). The one check behind every stage's experiment file, so a
    typo such as ``mc_batch_sise`` never runs with the base.yaml value unnoticed. {} without a file."""
    if not experiment:
        return {}
    exp = load_experiment(experiment, stage)
    for section, keys in sections.items():
        where = f"{experiment} (an experiment of the {stage} stage)" if section is None else f"{section} of {experiment}"
        check_keys(exp if section is None else exp.get(section), keys, where)
    return exp


def path(key: str) -> Path:
    """A path from base.yaml -> paths, resolved against the project root."""
    p = Path(load_config()["paths"][key])
    return p if p.is_absolute() else ROOT / p


def prompt_path(name: str) -> Path:
    return CONFIG_DIR / "prompts" / name


@lru_cache(maxsize=8)
def read_prompt(name: str) -> str:
    """The text of config/prompts/<name> (read once)."""
    return prompt_path(name).read_text(encoding="utf-8")


# ── data folders ─────────────────────────────────────────────────────────────

def prepared_dir() -> Path:
    """data/prepared/ -- Step 0 output (papers and MC questions)."""
    return path("prepared")


def runs_dir(stage: str) -> Path:
    """data/runs/<stage>/ -- one folder per run (vectors: one more level, the method)."""
    return path("data") / "runs" / stage


def cache_dir(stage: str) -> Path:
    """data/cache/<stage>/ -- resume cache of a stage, created on first use."""
    d = path("data") / "cache" / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


def splits_dir() -> Path:
    """data/splits/ -- one folder per split: <name>/split.csv and <name>/card.json."""
    return path("data") / "splits"
