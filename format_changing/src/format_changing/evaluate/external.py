"""Plain-file loaders and reconciliation helpers for sibling greedy baseline runs."""

from __future__ import annotations

import json
from pathlib import Path
import re

from shared_core.common.files import iter_jsonl_resume, stored_path
from shared_core.common.runs import UpstreamError

from .contrasts import paper_transitions, popqa_transitions
from .tables import EXTERNAL_RECONCILIATION_COLUMNS, _item_text, _mean_valid

_POPQA_BASELINE = "popqa_15shot_combined_outside"
_POPQA_PROMPT_FILE = "open_question_combined_outside.json"
_POPQA_PROMPT_SHA256 = "14740a9da5ace25a23baa82103f43cc2f0858b70da25cd63e5dd26854042bd76"
_POPQA_TSV_SHA256 = "9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b"
_POPQA_SHARD_RE = re.compile(r"^.+_qwen3-32b_greedy-all\.shard([1-4])of4$")

_STARTS_BASELINE = "starts_choice_greedy"
_STARTS_UNSHARDED_RE = re.compile(r"^.+_greedy-all-v3$")
_STARTS_SHARD_RE = re.compile(r"^.+_greedy-all-v3-s(\d+)of(\d+)$")


def _read_card(folder: Path) -> dict | None:
    card_path = folder / "run.json"
    if not card_path.exists():
        return None
    try:
        data = json.loads(card_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _sig_key(card: dict, *, include_inputs: bool = False, strip_shard: bool = False) -> str:
    settings = card.get("settings")
    if strip_shard and isinstance(settings, dict):
        settings = {k: v for k, v in settings.items() if k != "shard"}
    payload: dict = {"settings": settings, "git_commit": card.get("git_commit")}
    if include_inputs:
        payload["inputs"] = card.get("inputs")
    return json.dumps(payload, sort_keys=True)


def _pick_unique(label: str, candidates: list[tuple[Path, dict]], *, include_inputs: bool = False) -> tuple[Path, dict]:
    first_sig = _sig_key(candidates[0][1], include_inputs=include_inputs)
    for _, card in candidates[1:]:
        if _sig_key(card, include_inputs=include_inputs) != first_sig:
            names = ", ".join(p.name for p, _ in candidates)
            raise UpstreamError(f"conflicting complete runs for {label}: {names}")
    return candidates[-1]


def _unavailable(baseline: str, reason: str, runs: list[str] | None = None) -> dict:
    return {"baseline": baseline, "status": "unavailable", "reason": reason, "runs": runs or [], "rows": None}


def _missing_data_files(folders: list[Path]) -> list[str]:
    return [d.name for d in folders if not stored_path(d / "greedy.jsonl").exists()]


def _iter_rows_unique(folders: list[Path], id_key: str, expected_ids: list[str], value_fn) -> dict:
    wanted = set(expected_ids)
    seen: set = set()
    mapping: dict = {}
    for folder in folders:
        for row in iter_jsonl_resume(folder / "greedy.jsonl"):
            item_id = row[id_key]
            if item_id in seen:
                raise UpstreamError(f"duplicate {id_key} {item_id!r} in {folder.name}")
            seen.add(item_id)
            if item_id in wanted:
                mapping[item_id] = value_fn(row)
    return mapping


def _finalize_load(baseline: str, folders: list[Path], rel_prefix: str, id_key: str, expected_ids: list[str], value_fn) -> dict:
    found_refs = [f"{rel_prefix}/{d.name}" for d in folders]
    missing_files = _missing_data_files(folders)
    if missing_files:
        return _unavailable(baseline, f"missing greedy.jsonl(.gz) in: {', '.join(missing_files)}", found_refs)
    mapping = _iter_rows_unique(folders, id_key, expected_ids, value_fn)
    missing_ids = [item_id for item_id in expected_ids if item_id not in mapping]
    if missing_ids:
        return _unavailable(baseline, f"missing {len(missing_ids)} expected {id_key}(s)", found_refs)
    return {"baseline": baseline, "status": "available", "reason": "", "runs": found_refs, "rows": mapping}


def load_popqa_combined_outside_greedy(repo_root: Path, model: str, expected_text_ids: list[str]) -> dict:
    """Load the 4-shard qwen3-32b PopQA 15-shot combined_outside greedy run as plain files."""
    if model != "qwen3-32b":
        return {
            "baseline": _POPQA_BASELINE,
            "status": "not_applicable",
            "reason": "PopQA 15-shot combined_outside baseline applies to qwen3-32b reconciliation only",
            "runs": [],
            "rows": None,
        }
    rel_prefix = "popqa/data/runs/greedy"
    greedy_dir = Path(repo_root) / rel_prefix
    if not greedy_dir.is_dir():
        return _unavailable(_POPQA_BASELINE, f"missing directory: {greedy_dir}")

    by_shard: dict[int, list[tuple[Path, dict]]] = {}
    for entry in sorted(p for p in greedy_dir.iterdir() if p.is_dir()):
        match = _POPQA_SHARD_RE.match(entry.name)
        if not match:
            continue
        k = int(match.group(1))
        card = _read_card(entry)
        settings = (card or {}).get("settings") or {}
        if (
            not card
            or card.get("status") != "complete"
            or settings.get("model") != "qwen3-32b"
            or settings.get("prompt_file") != _POPQA_PROMPT_FILE
            or settings.get("shard") != {"k": k, "n": 4}
        ):
            continue
        by_shard.setdefault(k, []).append((entry, card))

    chosen = {
        k: _pick_unique(f"PopQA shard {k}of4", cands, include_inputs=True)
        for k, cands in sorted(by_shard.items())
    }
    found_refs = [f"{rel_prefix}/{chosen[k][0].name}" for k in sorted(chosen)]
    problems: list[str] = []
    missing_shards = [k for k in (1, 2, 3, 4) if k not in chosen]
    if missing_shards:
        problems.append(f"missing shard(s): {', '.join(str(k) for k in missing_shards)}")
    if not missing_shards:
        prompt_shas = {(chosen[k][1].get("settings") or {}).get("prompt_sha256") for k in (1, 2, 3, 4)}
        if len(prompt_shas) != 1 or (next(iter(prompt_shas)) not in (None, _POPQA_PROMPT_SHA256)):
            return _unavailable(_POPQA_BASELINE, f"prompt_sha256 mismatch across shards: {sorted(map(str, prompt_shas))}", found_refs)
        for k in (1, 2, 3, 4):
            for entry in chosen[k][1].get("inputs") or ():
                if isinstance(entry, dict) and Path(str(entry.get("file", ""))).name in ("test.tsv", "popqa_test.tsv"):
                    if entry.get("sha256") != _POPQA_TSV_SHA256:
                        return _unavailable(_POPQA_BASELINE, f"shard {k} test.tsv sha256 mismatch", found_refs)
    missing_files = _missing_data_files([chosen[k][0] for k in sorted(chosen)])
    if missing_files:
        problems.append(f"missing greedy.jsonl(.gz) in: {', '.join(missing_files)}")
    if problems:
        return _unavailable(_POPQA_BASELINE, "; ".join(problems), found_refs)
    return _finalize_load(
        _POPQA_BASELINE, [chosen[k][0] for k in (1, 2, 3, 4)], rel_prefix, "text_id", expected_text_ids, lambda r: r["text"]
    )


def _select_starts_choice_folders(greedy_dir: Path, model: str) -> tuple[list[Path], str]:
    unsharded: list[tuple[Path, dict]] = []
    sharded: dict[int, dict[int, list[tuple[Path, dict]]]] = {}
    for entry in sorted(p for p in greedy_dir.iterdir() if p.is_dir()):
        card = _read_card(entry)
        if not card or card.get("status") != "complete" or (card.get("settings") or {}).get("model") != model:
            continue
        if _STARTS_UNSHARDED_RE.match(entry.name):
            unsharded.append((entry, card))
            continue
        match = _STARTS_SHARD_RE.match(entry.name)
        if match:
            k, n = int(match.group(1)), int(match.group(2))
            if 1 <= k <= n:
                sharded.setdefault(n, {}).setdefault(k, []).append((entry, card))

    if unsharded:
        return [_pick_unique(f"starts_choice unsharded {model}", unsharded)[0]], ""
    if not sharded:
        return [], f"no complete starts_choice greedy run found for model {model!r}"

    for n in sorted(sharded, reverse=True):
        chosen_k = {
            k: _pick_unique(f"starts_choice {model} shard {k}of{n}", cands)
            for k, cands in sorted(sharded[n].items())
        }
        if len(chosen_k) == n:
            if len({_sig_key(c, strip_shard=True) for _, c in chosen_k.values()}) > 1:
                names = ", ".join(p.name for p, _ in chosen_k.values())
                raise UpstreamError(f"conflicting settings/git_commit across starts_choice shards: {names}")
            return [chosen_k[k][0] for k in range(1, n + 1)], ""

    best_n = max(sharded, key=lambda n: (len(sharded[n]), n))
    present = sorted(sharded[best_n])
    missing = [k for k in range(1, best_n + 1) if k not in present]
    return (
        [sharded[best_n][k][-1][0] for k in present],
        f"incomplete shard set (n={best_n}), missing shard(s): {', '.join(str(k) for k in missing)}",
    )


def load_starts_choice_greedy(repo_root: Path, model: str, expected_paper_ids: list[str]) -> dict:
    """Load complete unsharded or sharded starts_choice greedy-all-v3 run(s) as plain files."""
    rel_prefix = "starts_choice/data/runs/greedy"
    greedy_dir = Path(repo_root) / rel_prefix
    if not greedy_dir.is_dir():
        return _unavailable(_STARTS_BASELINE, f"missing directory: {greedy_dir}")

    folders, problem = _select_starts_choice_folders(greedy_dir, model)
    found_refs = [f"{rel_prefix}/{d.name}" for d in folders]
    problems = ([problem] if problem else [])
    missing_files = _missing_data_files(folders)
    if missing_files:
        problems.append(f"missing greedy.jsonl(.gz) in: {', '.join(missing_files)}")
    if problems:
        return _unavailable(_STARTS_BASELINE, "; ".join(problems), found_refs)
    return _finalize_load(
        _STARTS_BASELINE,
        folders,
        rel_prefix,
        "paper_id",
        expected_paper_ids,
        lambda r: {"text": r["text"], "finish_reason": r["finish_reason"]},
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
