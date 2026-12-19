"""End-to-end tests for format_changing.evaluate.pipeline: scope, externals, cross-model, and real YAMLs."""

from __future__ import annotations

import gzip
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
from shared_core.common.config import data_root, runs_dir
from shared_core.common.runs import UpstreamError, read_run_card, run_ref

from format_changing.common.inputs import load_papers, load_popqa, popqa_texts, select_limit
from format_changing.evaluate.pipeline import run_evaluate
from format_changing.evaluate.results import (
    CROSS_MODEL_SUMMARY_FILE, EXTERNAL_RECONCILIATION_FILE, POPQA_DIAG_BIBTEX_FILE,
    RECONCILIATION_FILE, load_evaluate_run,
)
from format_changing.generate.pipeline import run_generate

_ROOT = Path(__file__).resolve().parents[2]
_GEN_SCRIPT = _ROOT / "scripts" / "generate" / "run.py"
_EXP_DIR = _ROOT / "config" / "experiments"


def _write_yaml(tmp_path: Path, name: str, cfg: dict) -> Path:
    p = tmp_path / "exp" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


def _write_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)


def _make_starts_choice(repo_root: Path, model: str, paper_ids: list[str]) -> None:
    d = repo_root / "starts_choice" / "data" / "runs" / "greedy" / f"2026-12-18_{model}_greedy-all-v3"
    _write_gz(d / "greedy.jsonl.gz", [{"paper_id": pid, "text": "Alice Smith", "finish_reason": "stop"} for pid in paper_ids])
    (d / "run.json").write_text(json.dumps({"status": "complete", "git_commit": "abc", "settings": {"model": model}}), encoding="utf-8")


def _make_popqa_external(repo_root: Path, text_ids: list[str]) -> None:
    base = repo_root / "popqa" / "data" / "runs" / "greedy"
    for k in range(1, 5):
        d = base / f"2026-12-18_qwen3-32b_greedy-all.shard{k}of4"
        chunk = [tid for idx, tid in enumerate(text_ids) if idx % 4 == k - 1]
        _write_gz(d / "greedy.jsonl.gz", [{"text_id": tid, "text": "Answer"} for tid in chunk])
        card = {"status": "complete", "git_commit": "abc", "inputs": [], "settings": {
            "model": "qwen3-32b", "prompt_file": "open_question_combined_outside.json", "shard": {"k": k, "n": 4},
        }}
        (d / "run.json").write_text(json.dumps(card), encoding="utf-8")


def _load_gen_main():
    spec = importlib.util.spec_from_file_location("fc_gen_cli", _GEN_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


def _assert_no_compare_dir(tag: str) -> None:
    matches = list(runs_dir("evaluate").glob(f"*compare-{tag}*"))
    assert not matches, f"stranded compare dir(s) created on refusal: {matches}"


def _make_paper_eval(tmp_path: Path, tiny_model, tokenizer, model: str, cells: list[str], tag: str, limit: int):
    gen_exp = _write_yaml(tmp_path, f"gen_{tag}.yaml", {
        "description": "t", "step": "generate", "task": "paper", "model": model, "tag": f"g-{tag}",
        "inputs": ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl", "minyan_split.csv"],
        "cells": cells, "max_new_tokens": 5, "batch_size": 2, "score_batch_size": 2,
    })
    gen_runs = run_generate(gen_exp, limit=limit, model=tiny_model, tokenizer=tokenizer)
    eval_exp = _write_yaml(tmp_path, f"eval_{tag}.yaml", {
        "description": "t", "step": "evaluate", "task": "paper", "model": model, "tag": f"e-{tag}",
        "generate_tag": f"g-{tag}", "shards": 1, "cells": cells, "expected_limit": limit, "n_boot": 30, "seed": 42,
    })
    return gen_runs, eval_exp


def test_evaluate_paper_scope_externals_and_refusals(tmp_path, real_inputs, tokenizer, tiny_model):
    shutil.copytree(real_inputs, data_root() / "data" / "inputs")
    cells = ["nl_chat_0", "nl_chat_3", "list3", "list3_bibnames", "bib0", "bib3"]
    gen_runs, eval_exp = _make_paper_eval(tmp_path, tiny_model, tokenizer, "qwen3-32b", cells, "qp", 6)

    # Unavailable starts_choice_greedy + available step1_stored_greedy (external only)
    empty_repo = tmp_path / "empty_repo"
    eval_dir = run_evaluate(eval_exp, repo_root=empty_repo)
    loaded = load_evaluate_run(eval_dir)
    assert RECONCILIATION_FILE in loaded["card"]["written_tables"]
    assert EXTERNAL_RECONCILIATION_FILE in loaded["card"]["written_tables"]
    factors = {r["factor"] for r in loaded["tables"]["contrasts"]}
    assert {"paper_bridge", "shots", "scheme_vs_nl_chat_0"} <= factors
    assert {r["baseline"] for r in loaded["tables"]["transitions"]} == {"nl_chat_0"}
    assert {r["baseline"] for r in loaded["tables"]["reconciliation"]} == {"nl_chat_0"}
    ext_status = loaded["card"]["external_baselines"]
    assert ext_status["step1_stored_greedy"]["status"] == "available"
    assert ext_status["starts_choice_greedy"]["status"] == "unavailable"
    ext_rows = loaded["tables"]["external_reconciliation"]
    assert {(r["external_baseline"], r["status"]) for r in ext_rows} == {
        ("step1_stored_greedy", "available"),
        ("starts_choice_greedy", "unavailable"),
    }
    # Counter-example: self-match == 1.0, different cell outputs < 1.0
    recon_all = [r for r in loaded["tables"]["reconciliation"] if r["cohort"] == "all_9108"]
    by_cell = {r["cell"]: float(r["exact_text_match_rate"]) for r in recon_all}
    assert by_cell["nl_chat_0"] == 1.0
    assert by_cell["bib3"] < 1.0
    # No-op re-run
    assert run_evaluate(eval_exp, repo_root=empty_repo) == eval_dir

    # Available starts_choice_greedy in synthetic repo_root
    papers_all = load_papers(data_root() / "data" / "inputs", require_minyan=True)
    sel, _ = select_limit([{"item_id": p["paper_id"]} for p in papers_all], 6, task="paper")
    ext_repo = tmp_path / "ext_repo"
    _make_starts_choice(ext_repo, "qwen3-32b", [x["item_id"] for x in sel])
    eval_exp2 = _write_yaml(tmp_path, "eval_qp_ext.yaml", {
        "description": "t", "step": "evaluate", "task": "paper", "model": "qwen3-32b", "tag": "e-qp-ext",
        "generate_tag": "g-qp", "shards": 1, "cells": cells, "expected_limit": 6, "n_boot": 20, "seed": 42,
    })
    loaded_ext = load_evaluate_run(run_evaluate(eval_exp2, repo_root=ext_repo))
    assert loaded_ext["card"]["external_baselines"]["starts_choice_greedy"]["status"] == "available"
    assert {r["baseline"] for r in loaded_ext["tables"]["transitions"]} == {"nl_chat_0"}
    assert {(r["external_baseline"], r["status"]) for r in loaded_ext["tables"]["external_reconciliation"]} == {
        ("step1_stored_greedy", "available"),
        ("starts_choice_greedy", "available"),
    }

    # llama-3.1-8b NEVER mentions step1_stored_greedy anywhere
    _, llama_exp = _make_paper_eval(tmp_path, tiny_model, tokenizer, "llama-3.1-8b", ["nl_chat_0", "bib3"], "lp", 6)
    llama_dir = run_evaluate(llama_exp, repo_root=empty_repo)
    llama_loaded = load_evaluate_run(llama_dir)
    assert "step1_stored_greedy" not in llama_loaded["card"]["external_baselines"]
    for fn in ("transitions.csv", "reconciliation.csv", "external_reconciliation.csv"):
        assert "step1_stored_greedy" not in (llama_dir / fn).read_text(encoding="utf-8")
    assert {r["external_baseline"] for r in llama_loaded["tables"]["external_reconciliation"]} == {"starts_choice_greedy"}

    # Refusals: expected_limit, model_revision, git_commit
    bib3_dir, orig_card = gen_runs[-1], read_run_card(gen_runs[-1])
    for suffix, mut_card, exp_limit, match in (
        ("full", orig_card, None, None),
        ("rev", {**orig_card, "settings": {**orig_card["settings"], "model_revision": "other-rev"}}, 6, "model_revision"),
        ("git", {**orig_card, "git_commit": "deadbeef0000"}, 6, "git_commit"),
    ):
        (bib3_dir / "run.json").write_text(json.dumps(mut_card), encoding="utf-8")
        mm = _write_yaml(tmp_path, f"eval_qp_{suffix}.yaml", {
            "description": "t", "step": "evaluate", "task": "paper", "model": "qwen3-32b", "tag": f"e-qp-{suffix}",
            "generate_tag": "g-qp", "shards": 1, "cells": cells, "expected_limit": exp_limit, "n_boot": 20, "seed": 42,
        })
        with pytest.raises(UpstreamError, match=match):
            run_evaluate(mm, repo_root=empty_repo)


def test_evaluate_popqa_diag_and_cross_model_refusals(tmp_path, real_inputs, tokenizer, tiny_model):
    shutil.copytree(real_inputs, data_root() / "data" / "inputs")
    empty_repo = tmp_path / "empty_repo"

    # Track B PopQA (unavailable then available external)
    gen_b = _write_yaml(tmp_path, "gen_qb.yaml", {
        "description": "t", "step": "generate", "task": "popqa", "model": "qwen3-32b", "tag": "gqb",
        "inputs": ["popqa_test.tsv"], "cells": ["nl_chat_0", "kv_raw_0", "kv_chat_0"],
        "max_new_tokens": 4, "batch_size": 4, "score_batch_size": 4,
    })
    run_generate(gen_b, limit=8, model=tiny_model, tokenizer=tokenizer)
    eval_b = _write_yaml(tmp_path, "eval_qb.yaml", {
        "description": "t", "step": "evaluate", "task": "popqa", "model": "qwen3-32b", "tag": "eqb",
        "generate_tag": "gqb", "shards": 1, "cells": ["nl_chat_0", "kv_raw_0", "kv_chat_0"],
        "expected_limit": 8, "n_boot": 30, "seed": 42,
    })
    dir_b = run_evaluate(eval_b, repo_root=empty_repo)
    loaded_b = load_evaluate_run(dir_b)
    assert POPQA_DIAG_BIBTEX_FILE not in loaded_b["card"]["written_tables"]
    assert EXTERNAL_RECONCILIATION_FILE in loaded_b["card"]["written_tables"]
    assert "subset=all" not in {r["stratum"] for r in loaded_b["tables"]["transitions"]}
    assert "all" in {r["stratum"] for r in loaded_b["tables"]["transitions"]}
    assert loaded_b["card"]["external_baselines"]["popqa_15shot_combined_outside"]["status"] == "unavailable"
    assert {(r["external_baseline"], r["status"]) for r in loaded_b["tables"]["external_reconciliation"]} == {
        ("popqa_15shot_combined_outside", "unavailable"),
    }

    all_popqa = load_popqa(data_root() / "data" / "inputs")
    sel_q, _ = select_limit(popqa_texts(all_popqa), 8, task="popqa", popqa_rows=all_popqa)
    ext_repo = tmp_path / "ext_repo"
    _make_popqa_external(ext_repo, [t["text_id"] for t in sel_q])
    eval_b_ext = _write_yaml(tmp_path, "eval_qb_ext.yaml", {
        "description": "t", "step": "evaluate", "task": "popqa", "model": "qwen3-32b", "tag": "eqb-ext",
        "generate_tag": "gqb", "shards": 1, "cells": ["nl_chat_0", "kv_raw_0", "kv_chat_0"],
        "expected_limit": 8, "n_boot": 20, "seed": 42,
    })
    loaded_b_ext = load_evaluate_run(run_evaluate(eval_b_ext, repo_root=ext_repo))
    assert loaded_b_ext["card"]["external_baselines"]["popqa_15shot_combined_outside"]["status"] == "available"
    assert "popqa_15shot_combined_outside" not in {r["baseline"] for r in loaded_b_ext["tables"]["transitions"]}

    # Track A diag_full and diag_author + Paper (for cross_model refusals)
    for task, tag, limit in (("popqa_diag_full", "gqd", 8), ("popqa_diag_author", "gqa", 4)):
        g_exp = _write_yaml(tmp_path, f"gen_{tag}.yaml", {
            "description": "t", "step": "generate", "task": task, "model": "qwen3-32b", "tag": tag,
            "inputs": ["popqa_test.tsv"], "cells": ["chat0", "bib3"],
            "max_new_tokens": 4, "batch_size": 4, "score_batch_size": 4,
        })
        run_generate(g_exp, limit=limit, model=tiny_model, tokenizer=tokenizer)
    dir_d = run_evaluate(_write_yaml(tmp_path, "eval_qd.yaml", {
        "description": "t", "step": "evaluate", "task": "popqa_diag_full", "model": "qwen3-32b", "tag": "eqd",
        "generate_tag": "gqd", "shards": 1, "cells": ["chat0", "bib3"], "expected_limit": 8, "n_boot": 20, "seed": 42,
    }), repo_root=empty_repo)
    assert POPQA_DIAG_BIBTEX_FILE in load_evaluate_run(dir_d)["card"]["written_tables"]
    dir_a = run_evaluate(_write_yaml(tmp_path, "eval_qa.yaml", {
        "description": "t", "step": "evaluate", "task": "popqa_diag_author", "model": "qwen3-32b", "tag": "eqa",
        "generate_tag": "gqa", "shards": 1, "cells": ["chat0", "bib3"], "expected_limit": 4, "n_boot": 20, "seed": 42,
    }), repo_root=empty_repo)
    _, p_exp = _make_paper_eval(tmp_path, tiny_model, tokenizer, "qwen3-32b", ["nl_chat_0"], "cmp", 6)
    dir_p = run_evaluate(p_exp, repo_root=empty_repo)
    _, l_exp = _make_paper_eval(tmp_path, tiny_model, tokenizer, "llama-3.1-8b", ["nl_chat_0"], "cml", 6)
    dir_l = run_evaluate(l_exp, repo_root=empty_repo)

    # Synthetic full-limit copy and duplicate-model paper copy
    dir_p_full = runs_dir("evaluate") / "2026-12-18_qwen3-32b_e-cmp-full"
    shutil.copytree(dir_p, dir_p_full)
    p_card = read_run_card(dir_p_full)
    (dir_p_full / "run.json").write_text(
        json.dumps({**p_card, "settings": {**p_card["settings"], "expected_limit": None}}), encoding="utf-8"
    )
    dir_p_dup = runs_dir("evaluate") / "2026-12-18_qwen3-32b_e-cmp-dup"
    shutil.copytree(dir_p, dir_p_dup)

    # Valid cross_model run
    cm_ok = run_evaluate(_write_yaml(tmp_path, "cm_ok.yaml", {
        "description": "t", "step": "evaluate", "task": "cross_model", "tag": "cm-ok",
        "evaluate_runs": [run_ref(dir_p), run_ref(dir_l)],
    }))
    cm_card = load_evaluate_run(cm_ok)["card"]
    assert CROSS_MODEL_SUMMARY_FILE in cm_card["written_tables"]
    assert cm_card["settings"]["source_task"] == "paper"
    assert cm_card["settings"]["expected_limit"] == 6

    bad_cases = [
        ("paper-popqa", [run_ref(dir_p), run_ref(dir_b)], "single"),
        ("popqa-diag", [run_ref(dir_b), run_ref(dir_d)], "single"),
        ("diag-full-auth", [run_ref(dir_d), run_ref(dir_a)], "single"),
        ("smoke-full", [run_ref(dir_p), run_ref(dir_p_full)], "expected_limit"),
        ("dup-model", [run_ref(dir_p), run_ref(dir_p_dup)], "duplicate model"),
        ("nested-cm", [run_ref(cm_ok)], "cross_model"),
    ]
    for tag, refs, pattern in bad_cases:
        exp = _write_yaml(tmp_path, f"cm_{tag}.yaml", {
            "description": "t", "step": "evaluate", "task": "cross_model", "tag": f"bad-{tag}", "evaluate_runs": refs,
        })
        with pytest.raises(UpstreamError, match=pattern):
            run_evaluate(exp)
        _assert_no_compare_dir(f"bad-{tag}")


def test_real_yaml_smoke_end_to_end(tmp_path, real_inputs, tokenizer, tiny_model):
    shutil.copytree(real_inputs, data_root() / "data" / "inputs")
    gen_main = _load_gen_main()
    empty_repo = tmp_path / "empty_repo"
    specs = [
        ("generate_paper_qwen3_32b.yaml", "paper", "paper-v1", 5, ["nl_chat_0", "bib3"]),
        ("generate_popqa_qwen3_32b.yaml", "popqa", "popqa-v1", 16, ["nl_chat_0", "kv_raw_0"]),
        ("generate_popqa_diag_author_qwen3_32b.yaml", "popqa_diag_author", "popqa-diag-author-v1", 4, ["chat0", "bib3"]),
    ]
    for yaml_name, task, g_tag, limit, cells in specs:
        gen_main(
            ["--exp", str(_EXP_DIR / yaml_name), "--limit", str(limit), "--cells", ",".join(cells)],
            model=tiny_model, tokenizer=tokenizer,
        )
        ev_exp = _write_yaml(tmp_path, f"ev_{task}.yaml", {
            "description": "t", "step": "evaluate", "task": task, "model": "qwen3-32b", "tag": f"ev-{task}",
            "generate_tag": g_tag, "shards": 1, "cells": cells, "expected_limit": limit, "n_boot": 10, "seed": 42,
        })
        loaded = load_evaluate_run(run_evaluate(ev_exp, repo_root=empty_repo))
        assert "summary" in loaded["tables"] and "transitions" in loaded["tables"]
