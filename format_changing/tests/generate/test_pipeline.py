"""Tests for format_changing.generate.pipeline: end-to-end tiny-model runs, resume, shards, and CLI."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
from shared_core.common.config import data_root
from shared_core.common.files import iter_jsonl_resume, jsonl_line
from shared_core.common.runs import RunConfigError, read_run_card, run_ref

import format_changing.generate.pipeline as pipeline_mod
from format_changing.common.examples import FEWSHOT, FEWSHOT_IDS
from format_changing.generate.pipeline import run_generate
from format_changing.generate.results import GEN_FILE, load_run, load_shards

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "generate" / "run.py"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _write_exp(tmp_path: Path, name: str, cfg: dict) -> Path:
    p = tmp_path / "exp" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


def _pick_fewshot_plus_others(items: list[dict], limit: int, *, task: str, popqa_rows=None):
    assert task == "paper" and limit == 6
    fs = [x for x in items if x["paper_id"] in FEWSHOT_IDS]
    other = [x for x in items if x["paper_id"] not in FEWSHOT_IDS][:3]
    assert len(fs) == 3 and len(other) == 3
    return fs + other, "fewshot_plus_3"


def test_generate_paper_all_families_and_fewshot_alt(tmp_path, real_inputs, tokenizer, tiny_model, monkeypatch):
    root = data_root()
    shutil.copytree(real_inputs, root / "data" / "inputs")
    monkeypatch.setattr(pipeline_mod, "select_limit", _pick_fewshot_plus_others)
    cells = ["nl_chat_0", "bib3", "list3_bibnames", "json_raw_3", "md_table_chat_0", "wiki_infobox_raw_3"]
    exp = _write_exp(tmp_path, "generate_paper_test.yaml", {
        "description": "test", "step": "generate", "task": "paper", "model": "qwen3-32b", "tag": "t",
        "inputs": ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl", "minyan_split.csv"],
        "cells": cells, "max_new_tokens": 6, "batch_size": 2, "score_batch_size": 2,
    })
    runs = run_generate(exp, limit=6, model=tiny_model, tokenizer=tokenizer)
    assert len(runs) == len(cells)
    for cell, rd in zip(cells, runs, strict=True):
        loaded = load_run(rd)
        assert len(loaded["rows"]) == 6
        assert all(_HEX64.match(r["prompt_sha256"]) for r in loaded["rows"].values())
        card = loaded["card"]
        assert card["status"] == "complete"
        assert card["written"] == {"items": 6}
        assert "elapsed_seconds" in card["timing"]
        if cell in ("bib3", "list3_bibnames", "json_raw_3", "wiki_infobox_raw_3"):
            for e in FEWSHOT:
                assert loaded["rows"][e["paper_id"]]["shot_set"] == "fewshot_alt_bib3x1"
            for pid, r in loaded["rows"].items():
                if pid not in FEWSHOT_IDS:
                    assert r["shot_set"] == "fewshot_main"
        else:
            for r in loaded["rows"].values():
                assert r["shot_set"] == "zero_shot"
    # Re-run is a no-op with identical paths
    again = run_generate(exp, limit=6, model=tiny_model, tokenizer=tokenizer)
    assert again == runs
    # Changed settings refused
    bad_exp = _write_exp(tmp_path, "generate_paper_bad.yaml", {
        "description": "test", "step": "generate", "task": "paper", "model": "qwen3-32b", "tag": "t",
        "inputs": ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl", "minyan_split.csv"],
        "cells": ["nl_chat_0"], "max_new_tokens": 8, "batch_size": 2, "score_batch_size": 2,
    })
    with pytest.raises(RunConfigError):
        run_generate(bad_exp, limit=6, model=tiny_model, tokenizer=tokenizer)


def test_generate_resume_partial_batch_and_torn_line(tmp_path, real_inputs, tokenizer, tiny_model):
    root = data_root()
    shutil.copytree(real_inputs, root / "data" / "inputs")
    exp = _write_exp(tmp_path, "generate_resume.yaml", {
        "description": "test", "step": "generate", "task": "paper", "model": "qwen3-32b", "tag": "res",
        "inputs": ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl", "minyan_split.csv"],
        "cells": ["kv_raw_0"], "max_new_tokens": 5, "batch_size": 2, "score_batch_size": 2,
    })
    (done_dir,) = run_generate(exp, limit=6, model=tiny_model, tokenizer=tokenizer)
    full_rows = list(iter_jsonl_resume(done_dir / GEN_FILE))
    pids = [r["item_id"] for r in full_rows]
    # Simulate a crash mid-batch on a fresh run folder with the same settings
    sim_dir = done_dir.with_name(done_dir.name.replace("res-", "sim-"))
    sim_dir.mkdir(parents=True)
    with open(sim_dir / GEN_FILE, "w", encoding="utf-8") as f:
        for r in full_rows[:3]:  # batch 0 complete (2 rows), batch 1 partial (1 row)
            f.write(jsonl_line(r))
        f.write('{"item_id": "torn')  # torn tail without newline
    card = read_run_card(done_dir)
    card["status"] = "started"
    card.pop("written", None)
    (sim_dir / "run.json").write_text(json.dumps(card), encoding="utf-8")
    sim_exp = _write_exp(tmp_path, "generate_sim.yaml", {
        "description": "test", "step": "generate", "task": "paper", "model": "qwen3-32b", "tag": "sim",
        "inputs": ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl", "minyan_split.csv"],
        "cells": ["kv_raw_0"], "max_new_tokens": 5, "batch_size": 2, "score_batch_size": 2,
    })
    (resumed,) = run_generate(sim_exp, limit=6, model=tiny_model, tokenizer=tokenizer)
    assert resumed == sim_dir
    loaded = load_run(resumed)
    assert sorted(loaded["rows"]) == sorted(pids)
    assert all(_HEX64.match(r["prompt_sha256"]) for r in loaded["rows"].values())
    assert loaded["card"]["status"] == "complete"


def test_generate_shards_and_popqa_modes(tmp_path, real_inputs, tokenizer, tiny_model):
    root = data_root()
    shutil.copytree(real_inputs, root / "data" / "inputs")
    exp_b = _write_exp(tmp_path, "generate_popqa_b.yaml", {
        "description": "test", "step": "generate", "task": "popqa", "model": "qwen3-32b", "tag": "pb",
        "inputs": ["popqa_test.tsv"], "cells": ["json_chat_3"], "max_new_tokens": 4, "batch_size": 8, "score_batch_size": 8,
    })
    s1 = run_generate(exp_b, shard=(1, 2), limit=16, model=tiny_model, tokenizer=tokenizer)[0]
    s2 = run_generate(exp_b, shard=(2, 2), limit=16, model=tiny_model, tokenizer=tokenizer)[0]
    ids_1 = sorted(load_run(s1)["rows"])
    ids_2 = sorted(load_run(s2)["rows"])
    assert len(ids_1) == 8 and len(ids_2) == 8 and not (set(ids_1) & set(ids_2))
    # Reconstruct the combined 16 item_ids in shard order
    combined = [x for pair in zip(ids_1, ids_2, strict=True) for x in pair]
    merged = load_shards("pb-json_chat_3-smoke16", 2, "qwen3-32b", combined, expected_task="popqa", expected_cell="json_chat_3", expected_limit=16, check_limit=True)
    assert len(merged["rows"]) == 16
    assert all(r["suite"] == "track_b_popqa" for r in merged["rows"].values())
    assert all(_HEX64.match(r["prompt_sha256"]) for r in merged["rows"].values())
    assert load_run(s1)["card"]["settings"]["limit_strategy"] == "stratified_16_relations"
    # PopQA diag author smoke via CLI entry
    import importlib.util
    spec = importlib.util.spec_from_file_location("fc_gen_cli", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    exp_da = _write_exp(tmp_path, "generate_popqa_da.yaml", {
        "description": "test", "step": "generate", "task": "popqa_diag_author", "model": "qwen3-32b", "tag": "pda",
        "inputs": ["popqa_test.tsv"], "cells": ["bib3"], "max_new_tokens": 4, "batch_size": 4, "score_batch_size": 4,
    })
    (da_dir,) = mod.main(["--exp", str(exp_da), "--limit", "4"], model=tiny_model, tokenizer=tokenizer)
    da = load_run(da_dir)
    assert len(da["rows"]) == 4
    assert all(r["suite"] == "minyan_popqa_diag" for r in da["rows"].values())
    assert run_ref(da_dir).startswith("generate/")
