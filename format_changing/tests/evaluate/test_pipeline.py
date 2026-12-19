"""End-to-end tests for format_changing.evaluate.pipeline: scope, externals, symmetry, and real YAMLs."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
from shared_core.common.config import data_root, runs_dir
from shared_core.common.files import sha256_file
from shared_core.common.runs import UpstreamError, read_run_card, run_ref

from format_changing.common.inputs import MANIFEST, load_papers, select_limit
from format_changing.evaluate.external import POPQA_COMBINED_OUTSIDE_FILE, starts_choice_baseline_filename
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


def _write_verified_starts_choice(inputs_dir: Path, model: str, paper_ids: list[str]) -> Path:
    fname = starts_choice_baseline_filename(model)
    target = inputs_dir / fname
    with gzip.open(target, "wt", encoding="utf-8") as fh:
        for pid in paper_ids:
            fh.write(json.dumps({
                "paper_id": pid, "text": "Alice Smith", "finish_reason": "stop", "model": model,
                "model_revision": "test-rev", "chat_template_sha256": "test-chat",
            }) + "\n")
    manifest = inputs_dir / MANIFEST
    with open(manifest, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["file"] != fname]
    rows.append({"file": fname, "source": "synthetic-test", "sha256": sha256_file(target)})
    with open(manifest, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "source", "sha256"])
        w.writeheader()
        w.writerows(rows)
    return target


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


def test_evaluate_paper_scope_externals_symmetry_and_refusals(tmp_path, real_inputs, tokenizer, tiny_model):
    inputs_dir = data_root() / "data" / "inputs"
    shutil.copytree(real_inputs, inputs_dir)
    cells = ["nl_chat_0", "nl_chat_3", "list3", "list3_bibnames", "bib0", "bib3"]
    gen_runs, eval_exp = _make_paper_eval(tmp_path, tiny_model, tokenizer, "qwen3-32b", cells, "qp", 6)

    eval_dir = run_evaluate(eval_exp)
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
    assert {(r["external_baseline"], r["status"]) for r in loaded["tables"]["external_reconciliation"]} == {
        ("step1_stored_greedy", "available"),
        ("starts_choice_greedy", "unavailable"),
    }
    # F3: symmetric citations_le_32 cohort in every headline table
    for tname in ("summary", "transitions", "contrasts", "oracle_union", "parse_status", "reconciliation", "external_reconciliation"):
        assert "citations_le_32" in {r["cohort"] for r in loaded["tables"][tname]}, f"missing citations_le_32 in {tname}"
    ci_rows = [r for r in loaded["tables"]["contrasts"] if r["cohort"] == "citations_le_32"]
    assert ci_rows and all(r["ci_low"] != "" and r["ci_high"] != "" for r in ci_rows)

    recon_all = [r for r in loaded["tables"]["reconciliation"] if r["cohort"] == "all_9108"]
    by_cell = {r["cell"]: float(r["exact_text_match_rate"]) for r in recon_all}
    assert by_cell["nl_chat_0"] == 1.0
    assert by_cell["bib3"] < 1.0
    assert run_evaluate(eval_exp) == eval_dir

    # Optional starts_choice_greedy verified inside data/inputs/
    papers_all = load_papers(inputs_dir, require_minyan=True)
    sel, _ = select_limit([{"item_id": p["paper_id"]} for p in papers_all], 6, task="paper")
    sc_path = _write_verified_starts_choice(inputs_dir, "qwen3-32b", [x["item_id"] for x in sel])
    eval_exp2 = _write_yaml(tmp_path, "eval_qp_ext.yaml", {
        "description": "t", "step": "evaluate", "task": "paper", "model": "qwen3-32b", "tag": "e-qp-ext",
        "generate_tag": "g-qp", "shards": 1, "cells": cells, "expected_limit": 6, "n_boot": 20, "seed": 42,
    })
    loaded_ext = load_evaluate_run(run_evaluate(eval_exp2))
    assert loaded_ext["card"]["external_baselines"]["starts_choice_greedy"]["status"] == "available"
    assert {(r["external_baseline"], r["status"]) for r in loaded_ext["tables"]["external_reconciliation"]} == {
        ("step1_stored_greedy", "available"), ("starts_choice_greedy", "available"),
    }

    # Tampering with present optional starts_choice_greedy raises UpstreamError
    sc_path.write_bytes(b"corrupted")
    eval_exp_bad = _write_yaml(tmp_path, "eval_qp_bad_sc.yaml", {
        "description": "t", "step": "evaluate", "task": "paper", "model": "qwen3-32b", "tag": "e-qp-bad-sc",
        "generate_tag": "g-qp", "shards": 1, "cells": cells, "expected_limit": 6, "n_boot": 20, "seed": 42,
    })
    with pytest.raises(UpstreamError):
        run_evaluate(eval_exp_bad)
    sc_path.unlink()
    manifest_p = inputs_dir / MANIFEST
    with open(manifest_p, encoding="utf-8", newline="") as fh:
        kept = [r for r in csv.DictReader(fh) if r["file"] != sc_path.name]
    with open(manifest_p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "source", "sha256"])
        w.writeheader()
        w.writerows(kept)

    # llama-3.1-8b NEVER mentions step1_stored_greedy
    _, llama_exp = _make_paper_eval(tmp_path, tiny_model, tokenizer, "llama-3.1-8b", ["nl_chat_0", "bib3"], "lp", 6)
    llama_dir = run_evaluate(llama_exp)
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
            run_evaluate(mm)


def test_evaluate_popqa_mandatory_baseline_symmetry_and_cross_model(tmp_path, real_inputs, tokenizer, tiny_model):
    inputs_dir = data_root() / "data" / "inputs"
    shutil.copytree(real_inputs, inputs_dir)

    gen_b = _write_yaml(tmp_path, "gen_qb.yaml", {
        "description": "t", "step": "generate", "task": "popqa", "model": "qwen3-32b", "tag": "gqb",
        "inputs": ["popqa_test.tsv"], "cells": ["nl_chat_0", "kv_raw_0", "kv_chat_0"],
        "max_new_tokens": 4, "batch_size": 4, "score_batch_size": 4,
    })
    run_generate(gen_b, limit=32, model=tiny_model, tokenizer=tokenizer)
    eval_b = _write_yaml(tmp_path, "eval_qb.yaml", {
        "description": "t", "step": "evaluate", "task": "popqa", "model": "qwen3-32b", "tag": "eqb",
        "generate_tag": "gqb", "shards": 1, "cells": ["nl_chat_0", "kv_raw_0", "kv_chat_0"],
        "expected_limit": 32, "n_boot": 30, "seed": 42,
    })
    dir_b = run_evaluate(eval_b)
    loaded_b = load_evaluate_run(dir_b)
    assert POPQA_DIAG_BIBTEX_FILE not in loaded_b["card"]["written_tables"]
    assert EXTERNAL_RECONCILIATION_FILE in loaded_b["card"]["written_tables"]
    assert loaded_b["card"]["external_baselines"]["popqa_15shot_combined_outside"]["status"] == "available"
    assert "popqa_15shot_combined_outside" not in {r["baseline"] for r in loaded_b["tables"]["transitions"]}

    # F3: symmetric PopQA headline cohorts in all 6 analytical tables
    expected_cohorts = {"all", "surface_author", "s_pop<100"}
    assert expected_cohorts <= {r["cohort"] for r in loaded_b["tables"]["summary"]}
    assert expected_cohorts <= {r["stratum"] for r in loaded_b["tables"]["transitions"]}
    assert "subset=all" not in {r["stratum"] for r in loaded_b["tables"]["transitions"]}
    assert "subset=surface_author" not in {r["stratum"] for r in loaded_b["tables"]["transitions"]}
    assert "subset=non_author" in {r["stratum"] for r in loaded_b["tables"]["transitions"]}
    assert expected_cohorts <= {r["cohort"] for r in loaded_b["tables"]["contrasts"]}
    assert expected_cohorts <= {r["cohort"] for r in loaded_b["tables"]["oracle_union"]}
    assert expected_cohorts <= {r["cohort"] for r in loaded_b["tables"]["parse_status"]}
    ext_rows = loaded_b["tables"]["external_reconciliation"]
    assert {r["cohort"] for r in ext_rows} == expected_cohorts
    assert {r["status"] for r in ext_rows} == {"available"}

    # Missing or corrupted mandatory PopQA 15-shot baseline MUST raise UpstreamError
    baseline_path = inputs_dir / POPQA_COMBINED_OUTSIDE_FILE
    orig_bytes = baseline_path.read_bytes()
    for tag, action in (("eqb-corrupt", lambda: baseline_path.write_bytes(b"bad")), ("eqb-missing", baseline_path.unlink)):
        action()
        ev_bad = _write_yaml(tmp_path, f"{tag}.yaml", {
            "description": "t", "step": "evaluate", "task": "popqa", "model": "qwen3-32b", "tag": tag,
            "generate_tag": "gqb", "shards": 1, "cells": ["nl_chat_0", "kv_raw_0", "kv_chat_0"],
            "expected_limit": 32, "n_boot": 10, "seed": 42,
        })
        with pytest.raises(UpstreamError):
            run_evaluate(ev_bad)
    baseline_path.write_bytes(orig_bytes)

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
    }))
    assert POPQA_DIAG_BIBTEX_FILE in load_evaluate_run(dir_d)["card"]["written_tables"]
    dir_a = run_evaluate(_write_yaml(tmp_path, "eval_qa.yaml", {
        "description": "t", "step": "evaluate", "task": "popqa_diag_author", "model": "qwen3-32b", "tag": "eqa",
        "generate_tag": "gqa", "shards": 1, "cells": ["chat0", "bib3"], "expected_limit": 4, "n_boot": 20, "seed": 42,
    }))
    _, p_exp = _make_paper_eval(tmp_path, tiny_model, tokenizer, "qwen3-32b", ["nl_chat_0"], "cmp", 6)
    dir_p = run_evaluate(p_exp)
    _, l_exp = _make_paper_eval(tmp_path, tiny_model, tokenizer, "llama-3.1-8b", ["nl_chat_0"], "cml", 6)
    dir_l = run_evaluate(l_exp)

    dir_p_full = runs_dir("evaluate") / "2026-12-18_qwen3-32b_e-cmp-full"
    shutil.copytree(dir_p, dir_p_full)
    p_card = read_run_card(dir_p_full)
    (dir_p_full / "run.json").write_text(
        json.dumps({**p_card, "settings": {**p_card["settings"], "expected_limit": None}}), encoding="utf-8"
    )
    dir_p_dup = runs_dir("evaluate") / "2026-12-18_qwen3-32b_e-cmp-dup"
    shutil.copytree(dir_p, dir_p_dup)

    cm_ok = run_evaluate(_write_yaml(tmp_path, "cm_ok.yaml", {
        "description": "t", "step": "evaluate", "task": "cross_model", "tag": "cm-ok",
        "evaluate_runs": [run_ref(dir_p), run_ref(dir_l)],
    }))
    cm_card = load_evaluate_run(cm_ok)["card"]
    assert CROSS_MODEL_SUMMARY_FILE in cm_card["written_tables"]
    assert cm_card["settings"]["source_task"] == "paper"
    assert cm_card["settings"]["expected_limit"] == 6

    for tag, refs, pattern in (
        ("paper-popqa", [run_ref(dir_p), run_ref(dir_b)], "single"),
        ("popqa-diag", [run_ref(dir_b), run_ref(dir_d)], "single"),
        ("diag-full-auth", [run_ref(dir_d), run_ref(dir_a)], "single"),
        ("smoke-full", [run_ref(dir_p), run_ref(dir_p_full)], "expected_limit"),
        ("dup-model", [run_ref(dir_p), run_ref(dir_p_dup)], "duplicate model"),
        ("nested-cm", [run_ref(cm_ok)], "cross_model"),
    ):
        exp = _write_yaml(tmp_path, f"cm_{tag}.yaml", {
            "description": "t", "step": "evaluate", "task": "cross_model", "tag": f"bad-{tag}", "evaluate_runs": refs,
        })
        with pytest.raises(UpstreamError, match=pattern):
            run_evaluate(exp)
        _assert_no_compare_dir(f"bad-{tag}")


def test_real_yaml_smoke_end_to_end(tmp_path, real_inputs, tokenizer, tiny_model):
    shutil.copytree(real_inputs, data_root() / "data" / "inputs")
    gen_main = _load_gen_main()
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
        loaded = load_evaluate_run(run_evaluate(ev_exp))
        assert "summary" in loaded["tables"] and "transitions" in loaded["tables"]
