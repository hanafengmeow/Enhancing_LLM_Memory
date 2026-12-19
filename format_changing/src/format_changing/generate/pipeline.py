"""Resumable, batch-by-batch sharded GPU generation step for format_changing."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from shared_core.common.answer_runs.batches import append_batches, count_rows, plan_batches
from shared_core.common.config import model_spec, path
from shared_core.common.files import compress_jsonl, sha256_file, write_text_atomic
from shared_core.common.runs import (
    COMPLETE,
    STARTED,
    RunConfigError,
    check_settings,
    experiment_entry,
    file_entry,
    finished_with_settings,
    new_run_dir,
    read_run_card,
    run_ref,
    write_run_card,
)
from shared_core.common.shards import shard_card, take_shard
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity

from ..common.decoding import GREEDY, encode_prompt, generate_and_score
from ..common.experiments import cell_tag, load_generate_experiment
from ..common.inputs import (
    MINYAN_SPLIT_FILE,
    POPQA_FILE,
    load_papers,
    load_popqa,
    paper_method_view,
    popqa_method_view,
    popqa_texts,
    select_limit,
)
from ..common.parsers import extract_field
from ..common.prompts_matrix import PAPER_CELL_ALIASES, build_cell_prompt
from .results import GENERATION_COLUMNS, GEN_FILE, STEP, run_readme

SCORING = "teacher_forced_logits_to_keep"


def _resolve_requested_cells(exp: dict, cells: list[str] | None) -> list[str]:
    if cells is None:
        return list(exp["cells"])
    if not cells:
        raise RunConfigError("requested cells list is empty")
    allowed = set(exp["cells"])
    out = []
    for raw in cells:
        c = PAPER_CELL_ALIASES.get(raw, raw) if exp["task"] == "paper" else raw
        if c not in allowed:
            raise RunConfigError(f"cell {raw!r} is not configured in {exp['file']} (allowed: {exp['cells']})")
        if c not in out:
            out.append(c)
    return out


def _load_task_items(exp: dict, limit: int | None) -> tuple[list[dict], list[Path], str]:
    inputs_dir = path("data") / "inputs"
    task = exp["task"]
    if task == "paper":
        paper_files = [f for f in exp["inputs"] if f != MINYAN_SPLIT_FILE]
        if MINYAN_SPLIT_FILE not in exp["inputs"]:
            raise RunConfigError(f"paper task requires {MINYAN_SPLIT_FILE} in experiment inputs")
        papers = load_papers(inputs_dir, files=paper_files, require_minyan=True)
        views = [paper_method_view(p) for p in papers]
        selected, strategy = select_limit(views, limit, task="paper")
        return selected, [inputs_dir / f for f in exp["inputs"]], strategy
    if exp["inputs"] != [POPQA_FILE]:
        raise RunConfigError(f"{task} task requires inputs: [{POPQA_FILE}], got {exp['inputs']}")
    rows = load_popqa(inputs_dir)
    author_only = task == "popqa_diag_author"
    texts = popqa_texts(rows, author_only=author_only)
    views = [popqa_method_view(t, author_only=author_only) for t in texts]
    selected, strategy = select_limit(views, limit, task=task, popqa_rows=rows)
    return selected, [inputs_dir / POPQA_FILE], strategy


def _run_settings(
    exp: dict,
    cell: str,
    input_files: list[Path],
    n_items: int,
    limit: int | None,
    limit_strategy: str,
    shard: tuple[int, int] | None,
) -> dict:
    return {
        "task": exp["task"],
        "cell": cell,
        "model": exp["model"],
        "max_new_tokens": exp["max_new_tokens"],
        "batch_size": exp["batch_size"],
        "score_batch_size": exp["score_batch_size"],
        "decoding": GREEDY,
        "scoring": SCORING,
        "inputs_files": [file_entry(f)["file"] for f in input_files],
        "inputs_sha256": [sha256_file(f) for f in input_files],
        "limit": limit,
        "limit_strategy": limit_strategy,
        "shard": shard_card(shard),
        "n_items": n_items,
    }


def _peak_cuda_gb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    except Exception:  # noqa: BLE001
        return None
    return None


def _reset_peak_cuda() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        pass


def _generate_batch_rows(
    model,
    tokenizer,
    task: str,
    cell: str,
    batch: list[dict],
    batch_index: int,
    exp: dict,
) -> list[dict]:
    built = [build_cell_prompt(task, cell, item, tokenizer) for item in batch]
    stop_strings = built[0]["stop_strings"]
    if any(b["stop_strings"] != stop_strings for b in built):
        raise RunConfigError(f"inconsistent stop_strings inside cell {cell!r}")
    escape_aware = built[0]["format"] == "json"
    prompt_rows = [encode_prompt(tokenizer, b["prompt_text"], b["wrapper"]) for b in built]
    decoded = generate_and_score(
        model,
        tokenizer,
        prompt_rows,
        stop_strings,
        max_new_tokens=exp["max_new_tokens"],
        batch_size=exp["batch_size"],
        score_batch_size=exp["score_batch_size"],
        escape_aware_quote=escape_aware,
    )
    parser_task = "paper" if task == "paper" else "popqa"
    out = []
    for item, b, d in zip(batch, built, decoded, strict=True):
        extracted, status = extract_field(
            b["format"],
            d["trimmed_text"],
            d["finish_reason"],
            d["matched_stop_str"],
            task=parser_task,
            wrapper=b["wrapper"],
        )
        out.append({
            "item_id": item["item_id"],
            "batch_index": batch_index,
            "cell": cell,
            "task": task,
            "suite": b["suite"],
            "shot_set": b["shot_set"],
            "prompt_tokens": d["prompt_tokens"],
            "prompt_sha256": hashlib.sha256(b["prompt_text"].encode("utf-8")).hexdigest(),
            "raw_text": d["raw_text"],
            "trimmed_text": d["trimmed_text"],
            "extracted_answer": extracted,
            "parse_status": status,
            "finish_reason": d["finish_reason"],
            "stop_kind": d["stop_kind"],
            "stop_token_id": d["stop_token_id"],
            "matched_stop_str": d["matched_stop_str"],
            "token_ids": d["token_ids"],
            "token_logps": d["token_logps"],
            "n_scored": d["n_scored"],
            "logp_sum": d["logp_sum"],
            "logp_mean": d["logp_mean"],
            "stop_logp": d["stop_logp"],
        })
    return out


def _run_one_cell(
    exp: dict,
    cell: str,
    items: list[dict],
    input_files: list[Path],
    limit: int | None,
    limit_strategy: str,
    shard: tuple[int, int] | None,
    accept_code_change: str | None,
    model,
    tokenizer,
    base_tag: str,
) -> Path:
    run_dir = new_run_dir(STEP, exp["model"], cell_tag(base_tag, cell, limit, shard))
    settings = _run_settings(exp, cell, input_files, len(items), limit, limit_strategy, shard)
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)
    settings = {**settings, **model_identity(model, tokenizer)}
    check_settings(run_dir, settings)
    write_run_card(
        run_dir,
        status=STARTED,
        settings=settings,
        **experiment_entry(exp["file"]),
        inputs=[file_entry(f) for f in input_files],
        expected={"items": len(items)},
    )
    _reset_peak_cuda()
    t0 = time.time()
    append_batches(
        run_dir / GEN_FILE,
        plan_batches(items, exp["batch_size"]),
        key_of=lambda x: (x["item_id"],),
        answer=lambda b, batch: _generate_batch_rows(model, tokenizer, exp["task"], cell, batch, b, exp),
        label=f"{STEP}:{cell}",
        columns=GENERATION_COLUMNS,
        row_key=lambda r: (r["item_id"],),
    )
    elapsed = round(time.time() - t0, 3)
    written = {"items": count_rows(run_dir / GEN_FILE)}
    if written != read_run_card(run_dir)["expected"]:
        raise RunConfigError(f"{run_ref(run_dir)}: written {written}, expected {{'items': {len(items)}}}")
    timing = {
        "elapsed_seconds": elapsed,
        "items_per_second": round(len(items) / elapsed, 3) if elapsed > 0 else None,
        "peak_cuda_gb": _peak_cuda_gb(),
    }
    card = write_run_card(run_dir, written=written, timing=timing)
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    compress_jsonl(run_dir / GEN_FILE)
    print(json.dumps({"run": str(run_dir), "cell": cell, "items": len(items), "elapsed_s": elapsed}))
    return run_dir


def run_generate(
    exp_name: str | Path,
    *,
    cells: list[str] | None = None,
    shard: tuple[int, int] | None = None,
    limit: int | None = None,
    tag: str | None = None,
    accept_code_change: str | None = None,
    model=None,
    tokenizer=None,
) -> list[Path]:
    """Run greedy generation and teacher-forced scoring for one or more cells."""
    exp = load_generate_experiment(exp_name)
    requested = _resolve_requested_cells(exp, cells)
    selected, input_files, limit_strategy = _load_task_items(exp, limit)
    items = take_shard(selected, shard)
    if not items:
        raise RunConfigError("no items selected for this run/shard")
    base_tag = tag or exp["tag"]
    pending = []
    for cell in requested:
        run_dir = new_run_dir(STEP, exp["model"], cell_tag(base_tag, cell, limit, shard))
        settings = _run_settings(exp, cell, input_files, len(items), limit, limit_strategy, shard)
        if not finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
            pending.append(cell)
    if pending and model is None:
        model, tokenizer = load_model(model_spec(exp["model"])["hf_id"])
    out = []
    for cell in requested:
        if cell not in pending:
            run_dir = new_run_dir(STEP, exp["model"], cell_tag(base_tag, cell, limit, shard))
            print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
            out.append(run_dir)
            continue
        out.append(
            _run_one_cell(
                exp, cell, items, input_files, limit, limit_strategy, shard,
                accept_code_change, model, tokenizer, base_tag,
            )
        )
    return out
