"""An experiment file of analysis/ (found by path or by name in analysis/config/experiments/; every key of its analysis
required and checked, as gen_select/src/gen_select/common/experiment.py does for gen-select's: when a third folder needs
this loader it moves into core/), and ``reading``: the sibling folder whose finished run an analysis reads.

The core keeps one data root at a time (shared_core.common.config: the experiment named by $CORE_EXPERIMENT, or the folder
$CORE_DATA_ROOT points at in a cluster job). An analysis writes under analysis/data/ but reads a run of another folder,
e.g. gen_select/data/runs/sample/<run>, through that folder's own results loader, which resolves run references below
the current data root. ``reading(folder)`` moves both variables to that sibling for a ``with`` block and restores them
after it, whatever happens inside.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import yaml
from shared_core.common.config import (DATA_ROOT_ENV, EXPERIMENT_ENV, ConfigError, check_keys, model_spec,
                                       registered_experiments, use_experiment)

FOLDER = Path(__file__).resolve().parents[3]                 # analysis/
EXPERIMENT = FOLDER.name
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"


def experiment_file(name: str | Path) -> Path:
    """An experiment file given as a path (relative to the current folder), or by its name in
    analysis/config/experiments/; returned absolute, so run.json names exactly the file that was read."""
    p = Path(name)
    if p.is_file():
        return p.resolve()
    q = EXPERIMENTS_DIR / p.name
    if q.is_file():
        return q
    raise ConfigError(f"no experiment file {name} (nor {q})")


def load_experiment(name: str | Path, step: str, keys: tuple[str, ...], positive_ints: tuple[str, ...]) -> dict:
    """The settings of an experiment file of the analysis ``step``: every key of ``keys`` present (the code holds no
    second default), none other; ``step`` matching; each of ``positive_ints`` an integer of at least 1; ``model`` a key
    of models.yaml. Returns the settings with ``file`` (the absolute path read)."""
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
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {step!r} analysis")
    bad = [k for k in positive_ints if isinstance(exp[k], bool) or not isinstance(exp[k], int) or exp[k] < 1]
    if bad:
        raise ConfigError(f"{file.name}: {bad} must be integers of at least 1")
    model_spec(exp["model"])                                   # a key of models.yaml, else ConfigError
    return {**exp, "file": file}


def load_section(exp: dict, key: str, keys: tuple[str, ...]) -> dict:
    """The mapping ``exp[key]`` of an experiment file (a nested section, e.g. the source of a score run): every key of
    ``keys`` present and none other, as at the top level (no second default in code); ConfigError otherwise."""
    where = f"{exp['file'].name}: {key}"
    section = check_keys(exp[key], keys, where)
    missing = [k for k in keys if k not in section]
    if missing:
        raise ConfigError(f"{where}: missing keys {missing} (every key is required)")
    return section


def sibling_folder(name: str) -> str:
    """``name`` checked to be a registered experiment folder other than analysis itself (ConfigError otherwise)."""
    if name == EXPERIMENT or name not in registered_experiments():
        raise ConfigError(f"{name!r} is not another registered experiment folder (experiments.txt)")
    return name


@contextmanager
def reading(folder: str):
    """Inside the block the core's data root is the sibling experiment folder ``folder`` (its data/runs/ is where run
    references resolve, so its results loaders read its runs); afterwards the variables are exactly as before. A
    cluster job's $CORE_DATA_ROOT (<the clone>/<experiment>) is moved to <the clone>/<folder> likewise. ``folder`` is
    checked where the experiment file is read (``sibling_folder``)."""
    before = {k: os.environ.get(k) for k in (EXPERIMENT_ENV, DATA_ROOT_ENV)}
    try:
        use_experiment(folder)
        if before[DATA_ROOT_ENV]:
            os.environ[DATA_ROOT_ENV] = str(Path(before[DATA_ROOT_ENV]).parent / folder)
        yield
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
