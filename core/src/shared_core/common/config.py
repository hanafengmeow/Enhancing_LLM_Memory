"""Settings, the experiment that uses the core, and its paths.

Settings come from core/config/base.yaml (the sections of config/base.yaml the copied code reads) and
core/config/models.yaml (one entry per model). ROOT is core/ (config/ and the prompts are read there); REPO is the
repository that holds core/, every experiment folder and experiments.txt, the one registry of experiment folders
(``registered_experiments``).

An experiment's entry point calls ``use_experiment(<folder name>)`` once; its data (every path of base.yaml ->
paths) is then read and written under ``data_root()``: $CORE_DATA_ROOT when set, else REPO/<folder name>. A cluster
job runs its code from a snapshot of its commit (~/elm_jobs/<job id>, scripts/cluster/job.sh) and sets
CORE_DATA_ROOT to <the main clone>/<folder name>, so its results land there and a later pull never changes the job's
code. The root's data/ (CAA's) is never read or written here, except the shared backup claim (offsite/transfer.py).

Data layout of an experiment folder (structure.md section 6, data.md):

    <name>/data/inputs/             the copied input files and their manifest.csv (file, source, sha256)
    <name>/data/runs/<step>/<run_id>/   every result
    <name>/data/cache/<stage>/      resume caches and run claims (deletable, never a result; git-ignored)
    <name>/data/offsite.csv         what of <name>/data/ is in the Hugging Face backup
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]       # the project of this code: config/ and the prompts are read here
CONFIG_DIR = ROOT / "config"
REPO = ROOT.parent                               # the repository: core/ and every experiment folder
REGISTRY = REPO / "experiments.txt"             # the one registry of experiment folders (registered_experiments)
DATA_ROOT_ENV = "CORE_DATA_ROOT"                 # set by scripts/cluster/job.sh: <the clone>/<experiment>, whose data/ a job writes
EXPERIMENT_ENV = "CORE_EXPERIMENT"               # the experiment folder that uses the core (use_experiment)
BASE_FILE = "base.yaml"
MODELS_FILE = "models.yaml"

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


def data_root() -> Path:
    """The experiment folder whose data/ is read and written: $CORE_DATA_ROOT when set (a cluster job: <the main
    clone>/<experiment>, while the job's code runs from its snapshot), else REPO/<experiment>. The one place that decides where the data is; every
    reader and writer of data/ goes through it (``path``, ``runs.file_entry``, ``runs.resolve_run``,
    push_results.py)."""
    env = os.environ.get(DATA_ROOT_ENV)
    return Path(env).resolve() if env else REPO / experiment()


def registered_experiments() -> dict[str, str]:
    """experiments.txt at the repository root, the one registry of experiment folders (also read by
    tests/test_experiments.py and scripts/cluster/env.sh): ``{name: reason}``, one line per folder, "#" comments."""
    out = {}
    for line in REGISTRY.read_text(encoding="utf-8").splitlines():
        name, _, reason = line.split("#", 1)[0].strip().partition(" ")
        if name:
            out[name] = reason.strip()
    return out


def use_experiment(name: str) -> None:
    """Called once by an experiment's entry point: the folder whose data/ and code the core's runs use."""
    if name not in registered_experiments():
        raise ConfigError(f"{name} is not in {REGISTRY.name}: register the folder first (structure.md section 6)")
    if not (REPO / name / "src" / name).is_dir():
        raise ConfigError(f"no experiment folder {REPO / name} with src/{name}/")
    os.environ[EXPERIMENT_ENV] = name


def experiment() -> str:
    """The experiment folder that uses the core; ConfigError when use_experiment was not called."""
    name = os.environ.get(EXPERIMENT_ENV)
    if not name:
        raise ConfigError("call shared_core.common.config.use_experiment(<folder name>) first")
    return name


def path(key: str) -> Path:
    """A path from base.yaml -> paths (all of them are data: data/, prepared, external, the old team's repo),
    resolved against ``data_root()``."""
    p = Path(load_config()["paths"][key])
    return p if p.is_absolute() else data_root() / p


def prompt_path(name: str) -> Path:
    return CONFIG_DIR / "prompts" / name


@lru_cache(maxsize=8)
def read_prompt(name: str) -> str:
    """The text of config/prompts/<name> (read once)."""
    return prompt_path(name).read_text(encoding="utf-8")


# ── data folders ─────────────────────────────────────────────────────────────

def runs_dir(stage: str) -> Path:
    """data/runs/<stage>/ -- one folder per run (vectors: one more level, the method)."""
    return path("data") / "runs" / stage


def cache_dir(stage: str) -> Path:
    """data/cache/<stage>/ -- resume cache of a stage, created on first use."""
    d = path("data") / "cache" / stage
    d.mkdir(parents=True, exist_ok=True)
    return d

