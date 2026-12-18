"""The experiment-file checks the answer and the greedy steps share (moved from answer/pipeline.py when the greedy step
needed the same ones; code.md, reuse): where a file is found, and the checks of the keys both steps hold, each step
calling them in its own order around its own checks.

    experiment_file           a path, or a name in starts_choice/config/experiments/
    read_experiment           the file read: every key of the step required and none other, the step's name
    check_counts              whole numbers of at least 1
    check_papers_text_model   the input file list, the description and tag, the model key
"""

from __future__ import annotations

from pathlib import Path

import yaml
from shared_core.common.config import ConfigError, check_keys, model_spec

EXPERIMENTS_DIR = Path(__file__).resolve().parents[3] / "config" / "experiments"     # starts_choice/config/experiments/


def experiment_file(name: str | Path) -> Path:
    """An experiment file given as a path, or by its name in starts_choice/config/experiments/."""
    p = Path(name)
    if p.is_file():
        return p.resolve()
    if (EXPERIMENTS_DIR / p).is_file():
        return EXPERIMENTS_DIR / p
    raise ConfigError(f"no experiment file {name} (nor {EXPERIMENTS_DIR / p})")


def read_experiment(name: str | Path, keys: tuple[str, ...], step: str) -> tuple[dict, Path]:
    """``(the file's keys, the file)``: every key of ``keys`` present and none other (no default in code), ``step`` the
    step's name; else ConfigError."""
    file = experiment_file(name)
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(exp, keys, file.name)
    missing = [k for k in keys if k not in exp]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    if exp["step"] != step:
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {step!r} step")
    return exp, file


def check_counts(exp: dict, file: Path, counts: tuple[str, ...]) -> None:
    """Each key of ``counts`` a whole number of at least 1 (not a bool), else ConfigError."""
    for k in counts:
        if not isinstance(exp[k], int) or isinstance(exp[k], bool) or exp[k] < 1:
            raise ConfigError(f"{file.name}: {k} must be a whole number, at least 1")


def check_papers_text_model(exp: dict, file: Path) -> None:
    """``papers`` a non-empty list of different file names, ``description`` and ``tag`` non-empty text, ``model`` a key
    of core/config/models.yaml; else ConfigError."""
    files = exp["papers"]
    if not (isinstance(files, list) and files and all(isinstance(f, str) and f.strip() for f in files) and len(set(files)) == len(files)):
        raise ConfigError(f"{file.name}: papers must be a list of different file names of data/inputs/")
    for k in ("description", "tag"):
        if not isinstance(exp[k], str) or not exp[k].strip():
            raise ConfigError(f"{file.name}: {k} must be non-empty text")
    model_spec(exp["model"])                                   # a key of models.yaml, else ConfigError
