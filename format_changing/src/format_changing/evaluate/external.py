"""SHA-256-verified data/inputs baseline loaders and reconciliation helpers."""

from __future__ import annotations

import csv
import gzip
import json
import os
import zlib
from pathlib import Path

from shared_core.common.runs import UpstreamError

from ..common.inputs import MANIFEST, InputDataError, verify_manifest
from .contrasts import paper_transitions, popqa_transitions
from .tables import EXTERNAL_RECONCILIATION_COLUMNS, _item_text, _mean_valid

POPQA_BASELINE = "popqa_15shot_combined_outside"
POPQA_COMBINED_OUTSIDE_FILE = "popqa_qwen3_32b_15shot_combined_outside.jsonl.gz"
POPQA_PROMPT_FILE = "open_question_combined_outside.json"
POPQA_PROMPT_SHA256 = "14740a9da5ace25a23baa82103f43cc2f0858b70da25cd63e5dd26854042bd76"

STARTS_BASELINE = "starts_choice_greedy"
_VALID_FINISH = frozenset(("stop", "length"))


def starts_choice_baseline_filename(model: str) -> str:
    """Return the canonical optional starts_choice baseline filename in data/inputs/."""
    return f"starts_choice_greedy_{model}.jsonl.gz"


def _unavailable(baseline: str, reason: str) -> dict:
    return {
        "baseline": baseline, "status": "unavailable", "reason": reason,
        "runs": [], "input_file": None, "input_sha256": None, "rows": None,
    }


def _manifest_lists(inputs_dir: Path, filename: str) -> bool:
    manifest_path = inputs_dir / MANIFEST
    if not manifest_path.is_file():
        return False
    try:
        with open(manifest_path, encoding="utf-8", newline="") as fh:
            return any((row.get("file") or "").strip() == filename for row in csv.DictReader(fh))
    except (OSError, csv.Error) as exc:
        raise UpstreamError(f"failed to read {manifest_path}: {exc}") from exc


def _require_str(row: dict, key: str, filename: str, lineno: int) -> str:
    val = row.get(key)
    if not isinstance(val, str) or not val:
        raise UpstreamError(f"{filename}: line {lineno} missing/invalid non-empty string {key!r}")
    return val


def _load_verified_baseline_file(
    inputs_dir: Path,
    *,
    baseline: str,
    filename: str,
    model: str,
    id_key: str,
    expected_ids: list[str],
    value_fn,
    id_prefix: str | None = None,
    expected_prompt_file: str | None = None,
    expected_prompt_sha256: str | None = None,
    expected_model_revision: str | None = None,
    expected_chat_template_sha256: str | None = None,
) -> dict:
    """Verify manifest SHA-256 and validate every row of a baseline input file."""
    inputs_dir = Path(inputs_dir)
    try:
        verified = verify_manifest(inputs_dir, (filename,))
    except InputDataError as exc:
        raise UpstreamError(f"baseline {baseline!r} failed manifest check: {exc}") from exc

    digest = verified[filename]
    target = inputs_dir / filename
    wanted = set(expected_ids)
    seen: set[str] = set()
    mapping: dict = {}
    revisions: set[str] = set()
    chat_shas: set[str] = set()
    runs: set[str] = set()
    count = 0

    try:
        opener = gzip.open if target.name.endswith(".gz") else open
        with opener(target, "rt", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                count += 1
                if not isinstance(row, dict):
                    raise UpstreamError(f"{filename}: line {lineno} is not a JSON object")
                item_id = _require_str(row, id_key, filename, lineno)
                if id_prefix is not None and not item_id.startswith(id_prefix):
                    raise UpstreamError(f"{filename}: line {lineno} {id_key} {item_id!r} must start with {id_prefix!r}")
                if item_id in seen:
                    raise UpstreamError(f"{filename}: duplicate {id_key} {item_id!r} at line {lineno}")
                seen.add(item_id)

                text = row.get("text")
                if not isinstance(text, str):
                    raise UpstreamError(f"{filename}: line {lineno} missing/invalid string 'text'")
                finish = row.get("finish_reason")
                if finish not in _VALID_FINISH:
                    raise UpstreamError(f"{filename}: line {lineno} invalid finish_reason {finish!r}")
                row_model = _require_str(row, "model", filename, lineno)
                if row_model != model:
                    raise UpstreamError(f"{filename}: line {lineno} model {row_model!r} != expected {model!r}")

                rev = _require_str(row, "model_revision", filename, lineno)
                chat = _require_str(row, "chat_template_sha256", filename, lineno)
                revisions.add(rev)
                chat_shas.add(chat)
                if expected_prompt_file is not None and row.get("prompt_file") != expected_prompt_file:
                    raise UpstreamError(f"{filename}: line {lineno} prompt_file {row.get('prompt_file')!r} != {expected_prompt_file!r}")
                if expected_prompt_sha256 is not None and row.get("prompt_sha256") != expected_prompt_sha256:
                    raise UpstreamError(f"{filename}: line {lineno} prompt_sha256 {row.get('prompt_sha256')!r} != {expected_prompt_sha256!r}")

                if isinstance(row.get("source_run"), str) and row["source_run"]:
                    runs.add(row["source_run"])
                if item_id in wanted:
                    mapping[item_id] = value_fn(row)
    except (ValueError, OSError, EOFError, zlib.error) as exc:
        raise UpstreamError(f"baseline {baseline!r} corrupted in {filename}: {exc}") from exc

    if count == 0:
        raise UpstreamError(f"baseline {baseline!r} file {filename} is empty")
    if len(revisions) != 1:
        raise UpstreamError(f"{filename}: mixed model_revision values: {sorted(revisions)}")
    if len(chat_shas) != 1:
        raise UpstreamError(f"{filename}: mixed chat_template_sha256 values: {sorted(chat_shas)}")

    file_rev = next(iter(revisions))
    file_chat = next(iter(chat_shas))
    if expected_model_revision is not None and file_rev != expected_model_revision:
        raise UpstreamError(f"{filename}: model_revision {file_rev!r} != run {expected_model_revision!r}")
    if expected_chat_template_sha256 is not None and file_chat != expected_chat_template_sha256:
        raise UpstreamError(f"{filename}: chat_template_sha256 {file_chat!r} != run {expected_chat_template_sha256!r}")

    missing_ids = [item_id for item_id in expected_ids if item_id not in mapping]
    if missing_ids:
        raise UpstreamError(f"{filename}: missing {len(missing_ids)} expected {id_key}(s), first={missing_ids[0]!r}")

    return {
        "baseline": baseline,
        "status": "available",
        "reason": "",
        "runs": sorted(runs),
        "input_file": filename,
        "input_sha256": digest,
        "rows": mapping,
    }


def load_popqa_combined_outside_greedy(
    inputs_dir: Path,
    model: str,
    expected_text_ids: list[str],
    *,
    expected_model_revision: str | None = None,
    expected_chat_template_sha256: str | None = None,
) -> dict:
    """Load the mandatory verified qwen3-32b PopQA 15-shot baseline from data/inputs/."""
    if model != "qwen3-32b":
        return {
            "baseline": POPQA_BASELINE,
            "status": "not_applicable",
            "reason": "PopQA 15-shot combined_outside baseline applies to qwen3-32b reconciliation only",
            "runs": [],
            "input_file": None,
            "input_sha256": None,
            "rows": None,
        }
    return _load_verified_baseline_file(
        Path(inputs_dir),
        baseline=POPQA_BASELINE,
        filename=POPQA_COMBINED_OUTSIDE_FILE,
        model="qwen3-32b",
        id_key="text_id",
        expected_ids=expected_text_ids,
        value_fn=lambda r: r["text"],
        id_prefix="popqa:",
        expected_prompt_file=POPQA_PROMPT_FILE,
        expected_prompt_sha256=POPQA_PROMPT_SHA256,
        expected_model_revision=expected_model_revision,
        expected_chat_template_sha256=expected_chat_template_sha256,
    )


def load_starts_choice_greedy(
    inputs_dir: Path,
    model: str,
    expected_paper_ids: list[str],
    *,
    expected_model_revision: str | None = None,
    expected_chat_template_sha256: str | None = None,
) -> dict:
    """Load optional verified starts_choice greedy baseline from data/inputs/ only."""
    inputs_dir = Path(inputs_dir)
    fname = starts_choice_baseline_filename(model)
    if not os.path.lexists(inputs_dir / fname) and not _manifest_lists(inputs_dir, fname):
        return _unavailable(STARTS_BASELINE, f"optional verified baseline {fname} not present in {inputs_dir}")
    return _load_verified_baseline_file(
        inputs_dir,
        baseline=STARTS_BASELINE,
        filename=fname,
        model=model,
        id_key="paper_id",
        expected_ids=expected_paper_ids,
        value_fn=lambda r: {"text": r["text"], "finish_reason": r["finish_reason"]},
        expected_model_revision=expected_model_revision,
        expected_chat_template_sha256=expected_chat_template_sha256,
    )


def _reconcile_external(
    *, task: str, cohort: str, cell: str, external_baseline: str, primary_key: str,
    cell_scores: list[dict], ext_scores: list[dict] | None, status: str, reason: str, transition_fn,
) -> dict:
    n = len(cell_scores)
    cell_primary, _ = _mean_valid(cell_scores, primary_key)
    row: dict = {col: None for col in EXTERNAL_RECONCILIATION_COLUMNS}
    row.update({
        "task": task, "cohort": cohort, "cell": cell, "external_baseline": external_baseline,
        "status": status, "reason": reason, "n": n, "cell_primary": cell_primary,
    })
    if status != "available" or ext_scores is None:
        return row
    ext_primary, _ = _mean_valid(ext_scores, primary_key)
    matches = sum(1 for a, b in zip(cell_scores, ext_scores, strict=True) if _item_text(a) == _item_text(b))
    retained, recovered, lost, union_val = transition_fn(cell_scores, ext_scores)
    row.update({
        "external_primary": ext_primary,
        "diff_primary": (cell_primary - ext_primary) if (cell_primary is not None and ext_primary is not None) else None,
        "exact_text_match_count": matches,
        "exact_text_match_rate": matches / n if n else None,
        "retained": retained, "recovered": recovered, "lost": lost, "oracle_union": union_val,
    })
    return row


def reconcile_paper_external(
    cohort: str, cell: str, external_baseline: str, cell_scores: list[dict],
    ext_scores: list[dict] | None, *, status: str, reason: str = "",
) -> dict:
    """Build an EXTERNAL_RECONCILIATION_COLUMNS row for paper authorship scores."""
    def _tr(a: list[dict], b: list[dict]) -> tuple[int, int, int, float | None]:
        t = paper_transitions(a, b, cohort=cohort, cell=cell, baseline=external_baseline)
        return t["retained_m"], t["recovered_m"], t["lost_m"], t["oracle_union_any_rate"]

    return _reconcile_external(
        task="paper", cohort=cohort, cell=cell, external_baseline=external_baseline,
        primary_key="recall", cell_scores=cell_scores, ext_scores=ext_scores,
        status=status, reason=reason, transition_fn=_tr,
    )


def reconcile_popqa_external(
    cohort: str, cell: str, external_baseline: str, cell_scores: list[dict],
    ext_scores: list[dict] | None, *, status: str, reason: str = "",
) -> dict:
    """Build an EXTERNAL_RECONCILIATION_COLUMNS row for PopQA scores."""
    def _tr(a: list[dict], b: list[dict]) -> tuple[int, int, int, float | None]:
        t = popqa_transitions(a, b, stratum=cohort, cell=cell, baseline=external_baseline)
        return t["retained_correct"], t["recovered_correct"], t["lost_correct"], t["oracle_union_acc"]

    return _reconcile_external(
        task="popqa", cohort=cohort, cell=cell, external_baseline=external_baseline,
        primary_key="main_correct", cell_scores=cell_scores, ext_scores=ext_scores,
        status=status, reason=reason, transition_fn=_tr,
    )
