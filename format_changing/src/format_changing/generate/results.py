"""What a format_changing generate run writes and how it is read back.

Each cell runs as its own complete run folder:
    data/runs/generate/<date>_<model>_<tag>-<cell>[-smoke<N>][-s<I>of<N>]/generations.jsonl.gz
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.answer_runs.rows import checked_rows
from shared_core.common.files import iter_jsonl_resume, stored_path
from shared_core.common.provenance import code_changes_lines
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref
from shared_core.common.shards import take_shard

from ..common.experiments import shard_runs
from .validate import validate_card_inputs, validate_row

STEP = "generate"
GEN_FILE = "generations.jsonl"
PER_SHARD = ("shard", "n_items")

GENERATION_COLUMNS = {
    "item_id": "unique item identifier (paper_id for paper; popqa:<first_id> for PopQA distinct question text)",
    "batch_index": "0-based batch index inside this run or shard (batch_size items per batch in run order)",
    "cell": "canonical cell name (e.g. nl_chat_0, bib3, list3_bibnames, json_raw_3)",
    "task": "task key (paper, popqa, popqa_diag_full, popqa_diag_author)",
    "suite": "experimental suite tag (track_a_paper, track_b_paper, track_b_popqa, minyan_popqa_diag)",
    "shot_set": "demonstration set used (zero_shot, fewshot_main, fewshot_alt_bib3x1, popqa_fewshot_3)",
    "prompt_tokens": "token count of the encoded prompt including single leading BOS where applicable",
    "prompt_sha256": "lowercase SHA-256 hex digest of UTF-8 encoded prompt_text",
    "raw_text": "decoded generated tokens before the first stop token (or string-stop prefix), special tokens omitted",
    "trimmed_text": "raw_text with matched_stop_str stripped from its closing boundary",
    "extracted_answer": "deterministic answer extracted by common.parsers.extract_field (never dropped)",
    "parse_status": "clean, unclosed_eos, truncated_recovered, fallback_raw, placeholder, or empty",
    "finish_reason": "stop (stop token or format stop string) or length (hit max_new_tokens)",
    "stop_kind": "string, token, or length",
    "stop_token_id": "stop token id when stop_kind is token; null otherwise",
    "matched_stop_str": "format stop string stripped from raw_text when stop_kind is string; null otherwise",
    "token_ids": "generated token ids kept for this row (no stop token, no padding)",
    "token_logps": "teacher-forced float32 log probability of each id in token_ids",
    "n_scored": "len(token_ids) == len(token_logps); 0 for an empty token-stopped answer",
    "logp_sum": "sum of token_logps; 0.0 when n_scored == 0",
    "logp_mean": "logp_sum / n_scored; null when n_scored == 0",
    "stop_logp": "teacher-forced log probability of stop_token_id when stop_kind is token; null otherwise",
}


def complete_run_dir(ref: str | Path) -> Path:
    """Return the directory of a complete generate run holding generations.jsonl(.gz)."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (expected {STEP}/<run_id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(
            f"{ref}: no complete {STEP} run there (status {card.get('status') if card else None!r})"
        )
    if not stored_path(d / GEN_FILE).exists():
        raise UpstreamError(
            f"{run_ref(d)}: missing {GEN_FILE}.gz; fetch it with "
            f"python core/scripts/fetch.py --experiment format_changing --runs {run_ref(d)}"
        )
    return d


def load_run(
    ref: str | Path,
    columns: tuple[str, ...] | None = None,
    *,
    verify_inputs: bool = True,
) -> dict:
    """Load one complete generate run into {'card': dict, 'rows': {item_id: row}}."""
    d = complete_run_dir(ref)
    card = read_run_card(d)
    if verify_inputs:
        validate_card_inputs(card)
    out = {"card": card, "rows": {}}
    for r in checked_rows(iter_jsonl_resume(d / GEN_FILE), GENERATION_COLUMNS, f"{run_ref(d)}/{GEN_FILE}"):
        validate_row(r, card)
        iid = r["item_id"]
        if iid in out["rows"]:
            raise UpstreamError(f"{run_ref(d)}: duplicate item_id {iid!r} in {GEN_FILE}")
        out["rows"][iid] = r if columns is None else {k: r[k] for k in columns}
    recorded = (card.get("written") or {}).get("items")
    if len(out["rows"]) != recorded:
        raise UpstreamError(f"{run_ref(d)}: {len(out['rows'])} rows, run.json recorded {recorded}")
    return out


def load_shards(
    tag: str,
    n_shards: int,
    model: str,
    item_ids: list[str],
    columns: tuple[str, ...] | None = None,
    *,
    expected_task: str | None = None,
    expected_cell: str | None = None,
    expected_limit: int | None = None,
    check_limit: bool = False,
    verify_inputs: bool = True,
) -> dict:
    """Load all shards of a run tag and verify agreement and exact item coverage."""
    dirs, ignored = shard_runs(STEP, tag, n_shards, model)
    out = {
        "runs": [run_ref(d) for d in dirs],
        "ignored": ignored,
        "settings": None,
        "git_commit": None,
        "inputs": None,
        "rows": {},
    }
    first_commit = None
    first_inputs = None
    for i, d in enumerate(dirs, start=1):
        run = load_run(d, columns, verify_inputs=verify_inputs)
        s = run["card"].get("settings") or {}
        if s.get("model") != model:
            raise UpstreamError(f"{run_ref(d)}: model is {s.get('model')!r}, expected {model!r}")
        want_shard = None if n_shards == 1 else {"k": i, "n": n_shards}
        if s.get("shard") != want_shard:
            raise UpstreamError(f"{run_ref(d)}: shard is {s.get('shard')!r}, expected {want_shard!r}")
        if expected_task is not None and s.get("task") != expected_task:
            raise UpstreamError(f"{run_ref(d)}: task is {s.get('task')!r}, expected {expected_task!r}")
        if expected_cell is not None and s.get("cell") != expected_cell:
            raise UpstreamError(f"{run_ref(d)}: cell is {s.get('cell')!r}, expected {expected_cell!r}")
        if check_limit and s.get("limit") != expected_limit:
            raise UpstreamError(f"{run_ref(d)}: limit is {s.get('limit')!r}, expected {expected_limit!r}")
        shared = {k: v for k, v in s.items() if k not in PER_SHARD}
        commit = run["card"].get("git_commit")
        inputs = run["card"].get("inputs")
        if out["settings"] is None:
            out["settings"] = shared
            first_commit = commit
            first_inputs = inputs
        else:
            if shared != out["settings"]:
                diff = sorted(k for k in set(shared) | set(out["settings"]) if shared.get(k) != out["settings"].get(k))
                raise UpstreamError(f"{run_ref(d)} and {out['runs'][0]} differ in settings: {diff}")
            if commit != first_commit:
                raise UpstreamError(
                    f"{run_ref(d)} and {out['runs'][0]} differ in git_commit: {commit!r} vs {first_commit!r}"
                )
            if inputs != first_inputs:
                raise UpstreamError(
                    f"{run_ref(d)} and {out['runs'][0]} differ in inputs"
                )
        expected = take_shard(item_ids, None if n_shards == 1 else (i, n_shards))
        if sorted(run["rows"]) != sorted(expected):
            raise UpstreamError(
                f"{run_ref(d)} holds {len(run['rows'])} items, expected {len(expected)} for shard {i}/{n_shards}"
            )
        out["rows"].update(run["rows"])
    out["git_commit"] = first_commit
    out["inputs"] = first_inputs
    return out


def run_readme(card: dict) -> str:
    """Render README.md for one completed generate run."""
    s = card.get("settings") or {}
    t = card.get("timing") or {}
    timing_line = (
        f"- timing: {t.get('elapsed_seconds')} s ({t.get('items_per_second')} items/s); "
        f"peak CUDA: {t.get('peak_cuda_gb')} GB"
        if t else "- timing: not recorded"
    )
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "format_changing generate step (`format_changing/src/format_changing/generate/README.md`): "
        "greedy continuation and memory-safe teacher-forced scoring for one cell. Nothing is scored against gold here.", "",
        f"- status: {card.get('status')}; task: {s.get('task')}; cell: {s.get('cell')}; items: {s.get('n_items')}",
        f"- model: {s.get('model')} (revision {s.get('model_revision')}); chat_template_sha256: {s.get('chat_template_sha256')}",
        f"- limit: {s.get('limit')} ({s.get('limit_strategy')}); shard: {s.get('shard')}",
        f"- max_new_tokens: {s.get('max_new_tokens')}; batch_size: {s.get('batch_size')}; "
        f"score_batch_size: {s.get('score_batch_size')}; decoding: {s.get('decoding')}",
        "- inputs: " + ", ".join(f"{e['file']} ({e['sha256'][:8]})" for e in card.get("inputs", [])),
        f"- written: {card.get('written')}",
        timing_line,
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Columns", "", f"`{GEN_FILE}.gz`, one row per item:", "", "| Column | Meaning |", "|---|---|",
        *(f"| `{k}` | {v} |" for k, v in GENERATION_COLUMNS.items()), "",
        *code_changes_lines(card),
    ])
