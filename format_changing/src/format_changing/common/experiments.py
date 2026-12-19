"""Experiment YAML validation, canonical cell sets, and shard tag helpers."""

from __future__ import annotations

from pathlib import Path

import yaml

from shared_core.common.config import ConfigError, check_keys, model_spec
from shared_core.common.runs import UpstreamError, default_tag, read_run_card, run_ref
from shared_core.common.tagged_runs import runs_of_tag

from .prompts_matrix import PAPER_ALL_CELLS, POPQA_ALL_CELLS
from .prompts_minyan import TRACK_A_POPQA_DIAG_CELLS

TASKS = ("paper", "popqa", "popqa_diag_full", "popqa_diag_author")
EVALUATE_TASKS = (*TASKS, "cross_model")
GENERATE_KEYS = (
    "description", "step", "task", "model", "tag", "inputs",
    "cells", "max_new_tokens", "batch_size", "score_batch_size",
)
EVALUATE_KEYS = (
    "description", "step", "task", "model", "tag", "generate_tag",
    "shards", "cells", "expected_limit", "n_boot", "seed",
)
CROSS_MODEL_KEYS = (
    "description", "step", "task", "tag", "evaluate_runs",
)
EXPERIMENT_DIR = Path(__file__).resolve().parents[3] / "config" / "experiments"


def valid_cells_for_task(task: str) -> tuple[str, ...]:
    """Return the canonical valid cell names for a task."""
    if task == "paper":
        return PAPER_ALL_CELLS
    if task == "popqa":
        return POPQA_ALL_CELLS
    if task in ("popqa_diag_full", "popqa_diag_author"):
        return TRACK_A_POPQA_DIAG_CELLS
    raise ConfigError(f"unknown task {task!r}; expected one of {TASKS}")


def resolve_experiment_file(exp_name: str | Path) -> Path:
    """Resolve an experiment name or path to an existing YAML file."""
    candidate = Path(exp_name)
    if candidate.is_file():
        return candidate.resolve()
    name = str(exp_name)
    if not name.endswith((".yaml", ".yml")):
        name = f"{name}.yaml"
    resolved = EXPERIMENT_DIR / name
    if resolved.is_file():
        return resolved.resolve()
    raise ConfigError(f"experiment file not found: {exp_name!r} (looked in {EXPERIMENT_DIR})")


def _require_pos_int(value: object, key: str, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{where}: {key} must be a positive integer, got {value!r}")
    return value


def load_generate_experiment(exp_name: str | Path) -> dict:
    """Load and strictly validate a generate experiment YAML."""
    exp_file = resolve_experiment_file(exp_name)
    where = str(exp_file)
    with open(exp_file, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a YAML mapping, got {type(raw).__name__}")
    check_keys(raw, GENERATE_KEYS, where)
    missing = [k for k in GENERATE_KEYS if k not in raw]
    if missing:
        raise ConfigError(f"{where}: missing required key(s): {missing}")

    if not isinstance(raw["description"], str) or not raw["description"].strip():
        raise ConfigError(f"{where}: description must be a non-empty string")
    if raw["step"] != "generate":
        raise ConfigError(f"{where}: step must be 'generate', got {raw['step']!r}")
    task = raw["task"]
    if task not in TASKS:
        raise ConfigError(f"{where}: unknown task {task!r}; expected one of {TASKS}")
    if not isinstance(raw["model"], str) or not raw["model"].strip():
        raise ConfigError(f"{where}: model must be a non-empty string key of models.yaml")
    model_spec(raw["model"])
    if not isinstance(raw["tag"], str) or not raw["tag"].strip():
        raise ConfigError(f"{where}: tag must be a non-empty string")

    inputs = raw["inputs"]
    if not isinstance(inputs, list) or not inputs or not all(
        isinstance(x, str) and x.strip() for x in inputs
    ):
        raise ConfigError(f"{where}: inputs must be a non-empty list of non-empty strings")

    cells = raw["cells"]
    if not isinstance(cells, list) or not cells or not all(isinstance(c, str) for c in cells):
        raise ConfigError(f"{where}: cells must be a non-empty list of strings")
    if len(set(cells)) != len(cells):
        raise ConfigError(f"{where}: cells contains duplicate entries: {cells}")
    allowed = set(valid_cells_for_task(task))
    invalid = [c for c in cells if c not in allowed]
    if invalid:
        raise ConfigError(f"{where}: invalid cell(s) for task {task!r}: {invalid}")

    _require_pos_int(raw["max_new_tokens"], "max_new_tokens", where)
    _require_pos_int(raw["batch_size"], "batch_size", where)
    _require_pos_int(raw["score_batch_size"], "score_batch_size", where)
    return {**raw, "file": exp_file}


def load_evaluate_experiment(exp_name: str | Path) -> dict:
    """Load and strictly validate an evaluate or cross_model experiment YAML."""
    exp_file = resolve_experiment_file(exp_name)
    where = str(exp_file)
    with open(exp_file, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a YAML mapping, got {type(raw).__name__}")
    task = raw.get("task")
    if task not in EVALUATE_TASKS:
        raise ConfigError(f"{where}: unknown evaluate task {task!r}; expected one of {EVALUATE_TASKS}")
    keys = CROSS_MODEL_KEYS if task == "cross_model" else EVALUATE_KEYS
    check_keys(raw, keys, where)
    missing = [k for k in keys if k not in raw]
    if missing:
        raise ConfigError(f"{where}: missing required key(s): {missing}")
    if not isinstance(raw["description"], str) or not raw["description"].strip():
        raise ConfigError(f"{where}: description must be a non-empty string")
    if raw["step"] != "evaluate":
        raise ConfigError(f"{where}: step must be 'evaluate', got {raw['step']!r}")
    if not isinstance(raw["tag"], str) or not raw["tag"].strip():
        raise ConfigError(f"{where}: tag must be a non-empty string")
    if task == "cross_model":
        runs = raw["evaluate_runs"]
        if not isinstance(runs, list) or not runs or not all(isinstance(r, str) and r.strip() for r in runs):
            raise ConfigError(f"{where}: evaluate_runs must be a non-empty list of run refs")
        if len(set(runs)) != len(runs):
            raise ConfigError(f"{where}: evaluate_runs contains duplicates")
        return {**raw, "file": exp_file}
    if not isinstance(raw["model"], str) or not raw["model"].strip():
        raise ConfigError(f"{where}: model must be a non-empty string key of models.yaml")
    model_spec(raw["model"])
    if not isinstance(raw["generate_tag"], str) or not raw["generate_tag"].strip():
        raise ConfigError(f"{where}: generate_tag must be a non-empty string")
    _require_pos_int(raw["shards"], "shards", where)
    _require_pos_int(raw["n_boot"], "n_boot", where)
    if isinstance(raw["seed"], bool) or not isinstance(raw["seed"], int):
        raise ConfigError(f"{where}: seed must be an integer, got {raw['seed']!r}")
    exp_limit = raw["expected_limit"]
    if exp_limit is not None:
        _require_pos_int(exp_limit, "expected_limit", where)
    cells = raw["cells"]
    if not isinstance(cells, list) or not cells or not all(isinstance(c, str) for c in cells):
        raise ConfigError(f"{where}: cells must be a non-empty list of strings")
    if len(set(cells)) != len(cells):
        raise ConfigError(f"{where}: cells contains duplicate entries: {cells}")
    allowed = set(valid_cells_for_task(task))
    invalid = [c for c in cells if c not in allowed]
    if invalid:
        raise ConfigError(f"{where}: invalid cell(s) for task {task!r}: {invalid}")
    return {**raw, "file": exp_file}


def shard_tag(tag: str, shard: tuple[int, int] | None) -> str:
    """Append -s<I>of<N> for independent complete shard runs, or leave tag unchanged."""
    if shard is None:
        return tag
    k, n = shard
    if (
        isinstance(k, bool) or not isinstance(k, int)
        or isinstance(n, bool) or not isinstance(n, int)
        or n < 2 or not 1 <= k <= n
    ):
        raise ConfigError(f"invalid shard {shard!r}: expected (k, n) with n >= 2 and 1 <= k <= n")
    return f"{tag}-s{k}of{n}"


def cell_tag(
    base_tag: str,
    cell: str,
    limit: int | None = None,
    shard: tuple[int, int] | None = None,
) -> str:
    """Build deterministic run tag for a cell, optional smoke limit, and optional shard."""
    tag = f"{base_tag}-{cell}"
    if limit is not None:
        tag = f"{tag}-{default_tag(limit)}"
    return shard_tag(tag, shard)


def _run_version_signature(card: dict | None) -> dict:
    c = card or {}
    s = c.get("settings")
    s_dict = s if isinstance(s, dict) else {}
    return {
        "settings": s,
        "inputs": c.get("inputs"),
        "git_commit": c.get("git_commit"),
        "model_revision": c.get("model_revision"),
        "chat_template_sha256": c.get("chat_template_sha256"),
        "settings.model_revision": s_dict.get("model_revision"),
        "settings.chat_template_sha256": s_dict.get("chat_template_sha256"),
    }


def shard_runs(step: str, tag: str, n_shards: int, model: str) -> tuple[list[Path], list[str]]:
    """Find the earliest complete run for each shard 1..n_shards and list ignored extras."""
    if isinstance(n_shards, bool) or not isinstance(n_shards, int) or n_shards < 1:
        raise ValueError(f"n_shards must be an integer >= 1, got {n_shards!r}")
    found: list[Path] = []
    ignored: list[str] = []
    for i in range(1, n_shards + 1):
        want = shard_tag(tag, None if n_shards == 1 else (i, n_shards))
        done, other = runs_of_tag(step, model, want)
        if not done and not other:
            raise UpstreamError(f"shard {i} of {n_shards} is missing: no run tagged {want} under {step}/")
        if not done:
            raise UpstreamError(
                f"shard {i} of {n_shards} is incomplete: {', '.join(run_ref(p) for p in other)}"
            )
        if len(done) > 1:
            base = _run_version_signature(read_run_card(done[0]))
            for dup in done[1:]:
                sig = _run_version_signature(read_run_card(dup))
                if sig != base:
                    diff = sorted(k for k in base if sig[k] != base[k])
                    raise UpstreamError(
                        f"shard {i} of {n_shards} has conflicting complete runs for tag {want}: "
                        f"{run_ref(done[0])} and {run_ref(dup)} differ in {diff}"
                    )
        found.append(done[0])
        ignored.extend(run_ref(p) for p in [*done[1:], *other])
    return found, ignored
