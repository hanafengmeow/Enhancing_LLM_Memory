"""Strict validation for generate run cards, input manifests, and row invariants."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

from shared_core.common.config import path
from shared_core.common.runs import UpstreamError

from ..common.decoding import find_stop_string
from ..common.examples import FEWSHOT_IDS
from ..common.inputs import MANIFEST, MANIFEST_COLUMNS
from ..common.parsers import extract_field
from ..common.prompts_matrix import (
    POPQA_ALL_CELLS,
    STOP_STRINGS,
    TRACK_A_ONLY_PAPER_CELLS,
    TRACK_B_CELLS,
)
from ..common.prompts_minyan import MINYAN_STOP, MINYAN_WRAPPER, TRACK_A_POPQA_DIAG_CELLS

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_LOGP_TOL = 1e-5


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _read_manifest_hashes(inputs_dir: Path) -> dict[str, str]:
    manifest_path = inputs_dir / MANIFEST
    if not manifest_path.is_file():
        raise UpstreamError(f"missing manifest file: {manifest_path}")
    with open(manifest_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise UpstreamError(f"{manifest_path}: columns {reader.fieldnames}, expected {list(MANIFEST_COLUMNS)}")
        entries: dict[str, str] = {}
        for i, row in enumerate(reader, 1):
            if None in row or any(v is None for v in row.values()):
                raise UpstreamError(f"{manifest_path}: row {i} has wrong column count")
            name = row["file"].strip()
            sha = row["sha256"].strip()
            if not name or name in entries or not sha:
                raise UpstreamError(f"{manifest_path}: row {i} has invalid/duplicate entry {name!r}")
            entries[name] = sha
    return entries


def validate_card_inputs(card: dict, inputs_dir: Path | None = None) -> None:
    """Verify card['inputs'] against manifest.csv and settings.inputs_sha256 when present."""
    inputs = card.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise UpstreamError("run card inputs must be a non-empty list of {file, sha256} entries")
    target_dir = Path(inputs_dir) if inputs_dir is not None else path("data") / "inputs"
    manifest = _read_manifest_hashes(target_dir)
    shas: list[str] = []
    for i, entry in enumerate(inputs):
        if not isinstance(entry, dict):
            raise UpstreamError(f"run card inputs[{i}] must be a mapping")
        raw_file = entry.get("file")
        sha = entry.get("sha256")
        if not isinstance(raw_file, str) or not raw_file.strip():
            raise UpstreamError(f"run card inputs[{i}].file must be a non-empty string")
        if not isinstance(sha, str) or not sha.strip():
            raise UpstreamError(f"run card inputs[{i}].sha256 must be a non-empty string")
        name = Path(raw_file).name
        if name not in manifest:
            raise UpstreamError(f"input {name!r} is not listed in {target_dir / MANIFEST}")
        if sha != manifest[name]:
            raise UpstreamError(
                f"input {name!r} sha256 mismatch against manifest (card {sha}, manifest {manifest[name]})"
            )
        shas.append(sha)
    settings = card.get("settings")
    if isinstance(settings, dict) and "inputs_sha256" in settings:
        if settings["inputs_sha256"] != shas:
            raise UpstreamError(
                f"settings.inputs_sha256 {settings['inputs_sha256']!r} does not match card inputs {shas!r}"
            )


def expected_cell_spec(task: str, cell: str) -> dict:
    """Return expected format, wrapper, shot count, suite, stop_strings, and parser_task."""
    if task in ("popqa_diag_full", "popqa_diag_author"):
        if cell not in TRACK_A_POPQA_DIAG_CELLS:
            raise UpstreamError(f"cell {cell!r} is not allowed for task {task!r}")
        return {
            "fmt": cell,
            "wrapper": MINYAN_WRAPPER[cell],
            "shots": 0 if cell in ("chat0", "bib0") else 3,
            "suite": "minyan_popqa_diag",
            "stop_strings": MINYAN_STOP[cell],
            "parser_task": "popqa",
        }
    if task == "paper":
        if cell in TRACK_A_ONLY_PAPER_CELLS:
            return {
                "fmt": cell,
                "wrapper": MINYAN_WRAPPER[cell],
                "shots": 0 if cell == "bib0" else 3,
                "suite": "track_a_paper",
                "stop_strings": MINYAN_STOP[cell],
                "parser_task": "paper",
            }
        if cell not in TRACK_B_CELLS:
            raise UpstreamError(f"invalid canonical cell {cell!r} for task 'paper'")
        suite, parser_task = "track_b_paper", "paper"
    elif task == "popqa":
        if cell not in POPQA_ALL_CELLS:
            raise UpstreamError(f"invalid canonical cell {cell!r} for task 'popqa'")
        suite, parser_task = "track_b_popqa", "popqa"
    else:
        raise UpstreamError(f"unknown task {task!r}")
    body, shots_str = cell.rsplit("_", 1)
    fmt, wrapper = body.rsplit("_", 1)
    stop_key = f"nl_{wrapper}" if fmt == "nl" else fmt
    return {
        "fmt": fmt,
        "wrapper": wrapper,
        "shots": int(shots_str),
        "suite": suite,
        "stop_strings": STOP_STRINGS[stop_key],
        "parser_task": parser_task,
    }


def _expected_shot_set(task: str, spec: dict, item_id: object) -> str:
    if spec["shots"] == 0:
        return "zero_shot"
    if task == "paper":
        return "fewshot_alt_bib3x1" if item_id in FEWSHOT_IDS else "fewshot_main"
    if task in ("popqa_diag_full", "popqa_diag_author"):
        return "fewshot_main"
    return "popqa_fewshot_3"


def _validate_scores(row: dict, where: str) -> int:
    token_ids = row["token_ids"]
    token_logps = row["token_logps"]
    if not isinstance(token_ids, list) or not all(_is_int(t) for t in token_ids):
        raise UpstreamError(f"{where}: token_ids must be a list of ints")
    if not isinstance(token_logps, list) or not all(_is_finite_num(x) and float(x) <= _LOGP_TOL for x in token_logps):
        raise UpstreamError(f"{where}: token_logps must be a list of finite numbers <= 0")
    n_scored = row["n_scored"]
    if not _is_int(n_scored) or n_scored != len(token_ids) or n_scored != len(token_logps):
        raise UpstreamError(f"{where}: n_scored={n_scored!r} mismatches len(token_ids)={len(token_ids)} / len(token_logps)={len(token_logps)}")
    expected_sum = 0.0 if n_scored == 0 else float(sum(token_logps))
    logp_sum = row["logp_sum"]
    if not _is_finite_num(logp_sum) or abs(float(logp_sum) - expected_sum) > _LOGP_TOL:
        raise UpstreamError(f"{where}: logp_sum={logp_sum!r} mismatches expected {expected_sum!r}")
    logp_mean = row["logp_mean"]
    if n_scored == 0:
        if logp_mean is not None:
            raise UpstreamError(f"{where}: logp_mean must be None when n_scored == 0, got {logp_mean!r}")
    else:
        expected_mean = float(logp_sum) / n_scored
        if not _is_finite_num(logp_mean) or abs(float(logp_mean) - expected_mean) > _LOGP_TOL:
            raise UpstreamError(f"{where}: logp_mean={logp_mean!r} mismatches expected {expected_mean!r}")
    return n_scored


def _validate_stop(row: dict, s: dict, spec: dict, n_scored: int, where: str) -> None:
    stop_kind = row["stop_kind"]
    finish_reason = row["finish_reason"]
    raw_text = row["raw_text"]
    trimmed_text = row["trimmed_text"]
    if not isinstance(raw_text, str) or not isinstance(trimmed_text, str):
        raise UpstreamError(f"{where}: raw_text and trimmed_text must be strings")
    escape_aware = spec["fmt"] == "json"
    if stop_kind == "token":
        if finish_reason != "stop":
            raise UpstreamError(f"{where}: finish_reason must be 'stop' for stop_kind='token', got {finish_reason!r}")
        if not _is_int(row["stop_token_id"]):
            raise UpstreamError(f"{where}: stop_token_id must be an int for stop_kind='token'")
        if row["matched_stop_str"] is not None:
            raise UpstreamError(f"{where}: matched_stop_str must be None for stop_kind='token'")
        if not _is_finite_num(row["stop_logp"]) or float(row["stop_logp"]) > _LOGP_TOL:
            raise UpstreamError(f"{where}: stop_logp must be finite <= 0 for stop_kind='token'")
        if raw_text != trimmed_text:
            raise UpstreamError(f"{where}: raw_text must equal trimmed_text for stop_kind='token'")
        if spec["stop_strings"] and find_stop_string(raw_text, spec["stop_strings"], escape_aware_quote=escape_aware) is not None:
            raise UpstreamError(f"{where}: stop_kind='token' row contains an unstripped valid stop string")
    elif stop_kind == "string":
        if finish_reason != "stop":
            raise UpstreamError(f"{where}: finish_reason must be 'stop' for stop_kind='string', got {finish_reason!r}")
        if row["stop_token_id"] is not None:
            raise UpstreamError(f"{where}: stop_token_id must be None for stop_kind='string'")
        matched = row["matched_stop_str"]
        if matched not in spec["stop_strings"]:
            raise UpstreamError(f"{where}: matched_stop_str {matched!r} not in {spec['stop_strings']!r}")
        if row["stop_logp"] is not None:
            raise UpstreamError(f"{where}: stop_logp must be None for stop_kind='string'")
        if not raw_text.startswith(trimmed_text + matched):
            raise UpstreamError(f"{where}: raw_text must startswith trimmed_text + matched_stop_str")
        earliest = find_stop_string(raw_text, spec["stop_strings"], escape_aware_quote=escape_aware)
        if earliest != (len(trimmed_text), matched):
            raise UpstreamError(
                f"{where}: matched_stop_str {(len(trimmed_text), matched)!r} is not earliest valid stop {earliest!r}"
            )
    elif stop_kind == "length":
        if finish_reason != "length":
            raise UpstreamError(f"{where}: finish_reason must be 'length' for stop_kind='length', got {finish_reason!r}")
        if row["stop_token_id"] is not None:
            raise UpstreamError(f"{where}: stop_token_id must be None for stop_kind='length'")
        if row["matched_stop_str"] is not None:
            raise UpstreamError(f"{where}: matched_stop_str must be None for stop_kind='length'")
        if row["stop_logp"] is not None:
            raise UpstreamError(f"{where}: stop_logp must be None for stop_kind='length'")
        if raw_text != trimmed_text:
            raise UpstreamError(f"{where}: raw_text must equal trimmed_text for stop_kind='length'")
        if spec["stop_strings"] and find_stop_string(raw_text, spec["stop_strings"], escape_aware_quote=escape_aware) is not None:
            raise UpstreamError(f"{where}: stop_kind='length' row contains an unstripped valid stop string")
        if "max_new_tokens" in s and n_scored != s["max_new_tokens"]:
            raise UpstreamError(
                f"{where}: n_scored={n_scored} must equal max_new_tokens={s['max_new_tokens']!r} for stop_kind='length'"
            )
    else:
        raise UpstreamError(f"{where}: invalid stop_kind {stop_kind!r}")


def validate_row(row: dict, card: dict) -> None:
    """Validate one generation row against its run card settings, stop invariants, and parser."""
    s = card.get("settings") or {}
    task, cell = s.get("task"), s.get("cell")
    spec = expected_cell_spec(task, cell)
    where = f"item {row.get('item_id')!r}"
    if row["task"] != task:
        raise UpstreamError(f"{where}: task={row['task']!r} != card task {task!r}")
    if row["cell"] != cell:
        raise UpstreamError(f"{where}: cell={row['cell']!r} != card cell {cell!r}")
    if row["suite"] != spec["suite"]:
        raise UpstreamError(f"{where}: suite={row['suite']!r} != expected {spec['suite']!r}")
    want_shot_set = _expected_shot_set(task, spec, row["item_id"])
    if row["shot_set"] != want_shot_set:
        raise UpstreamError(f"{where}: shot_set={row['shot_set']!r} != expected {want_shot_set!r}")
    if not _is_int(row["batch_index"]) or row["batch_index"] < 0:
        raise UpstreamError(f"{where}: batch_index must be an int >= 0, got {row['batch_index']!r}")
    if not _is_int(row["prompt_tokens"]) or row["prompt_tokens"] < 1:
        raise UpstreamError(f"{where}: prompt_tokens must be an int >= 1, got {row['prompt_tokens']!r}")
    sha = row["prompt_sha256"]
    if not isinstance(sha, str) or not _HEX64_RE.match(sha):
        raise UpstreamError(f"{where}: prompt_sha256 must be 64-char lowercase hex, got {sha!r}")
    n_scored = _validate_scores(row, where)
    _validate_stop(row, s, spec, n_scored, where)
    extracted, status = extract_field(
        spec["fmt"], row["trimmed_text"], row["finish_reason"], row["matched_stop_str"],
        task=spec["parser_task"], wrapper=spec["wrapper"],
    )
    if row["extracted_answer"] != extracted:
        raise UpstreamError(f"{where}: extracted_answer={row['extracted_answer']!r} != parsed {extracted!r}")
    if row["parse_status"] != status:
        raise UpstreamError(f"{where}: parse_status={row['parse_status']!r} != parsed {status!r}")
