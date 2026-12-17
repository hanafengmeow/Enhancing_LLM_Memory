"""The recognize step's experiment file (design section 3): every key present and none other, each checked, no default
in code. One file per method serves every model: its ``pools`` table maps a key of models.yaml to K (the number of
forced starts the pool was built from) and K to the people run reference of that pool; the command line picks the
model and K (``pool_ref``).

    shared        description, step, method, version, prompt, papers, pools, batch_size
    binary (A)    labels ({yes, no}: the two label texts), top_k (next tokens stored at the first answer position)
    comparative   group_size, seed, reply_format (multi | single), empty_reply, reply_margin_tokens
The method's keys are checked by shared_core.recognition.settings (one rule for starts_choice and popqa); the shared
keys and the pools table here.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from shared_core.common.config import ConfigError, check_keys, model_spec
from shared_core.recognition.settings import METHOD_KEYS, check_method_settings

from .prompts import check_template, template_file
from .results import STEP

EXPERIMENTS_DIR = Path(__file__).resolve().parents[3] / "config" / "experiments"
SHARED_KEYS = ("description", "step", "method", "version", "prompt", "papers", "pools", "batch_size")


def _positive(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 1


def load_experiment(name: str | Path) -> dict:
    """The experiment file ``name`` (a path, or a file of starts_choice/config/experiments/), checked; its keys with
    ``file``. ConfigError for a key missing, unknown or of the other method, or a value out of range."""
    p = Path(name)
    file = p.resolve() if p.is_file() else EXPERIMENTS_DIR / p
    if not file.is_file():
        raise ConfigError(f"no experiment file {name} (nor {file})")
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    where = file.name
    check_keys(exp, SHARED_KEYS + tuple(k for keys in METHOD_KEYS.values() for k in keys), where)
    missing = [k for k in SHARED_KEYS if k not in exp]
    if missing:
        raise ConfigError(f"{where}: missing keys {missing} (every key is required)")
    check_method_settings(exp, where)                          # the method's keys: shared_core.recognition.settings
    method = exp["method"]
    if exp["step"] != STEP:
        raise ConfigError(f"{where}: step is {exp['step']!r}, this is the {STEP!r} step")
    for k in ("description", "version", "prompt"):
        if not isinstance(exp[k], str) or not exp[k].strip():
            raise ConfigError(f"{where}: {k} must be non-empty text")
    if not re.fullmatch(r"[A-Za-z0-9.-]+", exp["version"]):
        raise ConfigError(f"{where}: version is letters, digits, '.' and '-' only (it is part of the run folder's name)")
    files = exp["papers"]
    if not (isinstance(files, list) and files and all(isinstance(f, str) and f.strip() for f in files) and len(set(files)) == len(files)):
        raise ConfigError(f"{where}: papers must be a list of different file names of data/inputs/")
    if not _positive(exp["batch_size"]):
        raise ConfigError(f"{where}: batch_size must be a whole number, at least 1")
    check_template(template_file(exp["prompt"]), method)
    _check_pools(exp["pools"], where)
    return {**exp, "file": file}


def _check_pools(pools, where: str) -> None:
    """``pools``: {a key of models.yaml: {K, a whole number at least 1: "people/<run id>"}}, neither level empty."""
    if not isinstance(pools, dict) or not pools:
        raise ConfigError(f"{where}: pools must map a model (a key of models.yaml) to its pools by K")
    for model, table in pools.items():
        model_spec(model)                                          # ConfigError: unknown model
        if not isinstance(table, dict) or not table:
            raise ConfigError(f"{where}: pools: {model} must map K (8, 16, 32) to a people run reference")
        for k, ref in table.items():
            if not _positive(k):
                raise ConfigError(f"{where}: pools: {model}: K {k!r} must be a whole number, at least 1")
            if not (isinstance(ref, str) and ref.startswith("people/") and len(ref) > len("people/")):
                raise ConfigError(f"{where}: pools: {model}: K {k}: {ref!r} is not a people run reference people/<run id>")


def pool_ref(exp: dict, model_key: str, k: int) -> str:
    """The people run reference of ``model_key`` (a key of models.yaml) and ``k`` in the experiment's pools table;
    ConfigError for an unknown model, or a model or K the table does not hold."""
    model_spec(model_key)
    table = exp["pools"].get(model_key)
    if table is None:
        raise ConfigError(f"{exp['file'].name}: no pool for the model {model_key} (pools holds {sorted(exp['pools'])})")
    if k not in table:
        raise ConfigError(f"{exp['file'].name}: no pool of K {k} for {model_key} (it has K {sorted(table)})")
    return table[k]
