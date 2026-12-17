"""An experiment file of popqa: found by path or by name in popqa/config/experiments/, every key of its step required
and checked (code.md: the settings come from the experiment file, the code holds no second default)."""

from __future__ import annotations

from pathlib import Path

import yaml
from shared_core.common.config import ConfigError, check_keys, model_spec

FOLDER = Path(__file__).resolve().parents[3]                 # popqa/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"


def experiment_file(name: str | Path) -> Path:
    """An experiment file given as a path, or by its name in popqa/config/experiments/; returned absolute, so run.json
    names exactly the file that was read."""
    p = Path(name)
    if p.is_file():
        return p.resolve()
    q = EXPERIMENTS_DIR / p.name
    if q.is_file():
        return q
    raise ConfigError(f"no experiment file {name} (nor {q})")


def load_experiment(name: str | Path, step: str, keys: tuple[str, ...], positive_ints: tuple[str, ...]) -> dict:
    """The settings of an experiment file of ``step``: every key of ``keys`` present, none other; ``step`` matching;
    ``description`` and ``tag`` non-empty text; each of ``positive_ints`` an integer of at least 1; ``model`` a key of
    core/config/models.yaml; ``prompt``, when the step has it, a checked prompt file (prompt.load_prompt). Returns the settings with ``file`` (the absolute path read)."""
    file = experiment_file(name)
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(exp, keys, file.name)
    missing = [k for k in keys if k not in exp]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    blank = [k for k in ("description", "tag") if not isinstance(exp[k], str) or not exp[k].strip()]
    if blank:
        raise ConfigError(f"{file.name}: {blank} must be non-empty text (the tag names the run folder)")
    if exp["step"] != step:
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {step!r} step")
    bad = [k for k in positive_ints if isinstance(exp[k], bool) or not isinstance(exp[k], int) or exp[k] < 1]
    if bad:
        raise ConfigError(f"{file.name}: {bad} must be integers of at least 1")
    model_spec(exp["model"])                                   # a key of models.yaml, else ConfigError
    if "prompt" in keys:
        from .prompt import PromptError, load_prompt
        try:
            load_prompt(exp["prompt"])                         # a checked prompt file of popqa/config/prompts/
        except (PromptError, TypeError) as e:
            raise ConfigError(f"{file.name}: prompt: {e}") from None
    return {**exp, "file": file}


OVERRIDE = "model_override"


def with_model(exp: dict, model: str | None) -> dict:
    """The settings of ``exp`` with the model named on the command line (``--model``, a key of models.yaml) in place of
    the file's, the pair kept under ``model_override`` for the run card (override_fields); ``model`` None: ``exp``
    unchanged. The user, 2026-12-17: the upstream steps run six more models from the same experiment files, every other
    setting the file's."""
    if model is None:
        return exp
    model_spec(model)                                          # a key of models.yaml, else ConfigError
    return {**exp, "model": model, OVERRIDE: {"file": exp["model"], "command_line": model}}


def override_fields(exp: dict) -> dict:
    """The run card's record of a --model override (``{"model_override": {"file", "command_line"}}``), else nothing,
    so a run without --model writes the card it always wrote."""
    return {OVERRIDE: exp[OVERRIDE]} if OVERRIDE in exp else {}
