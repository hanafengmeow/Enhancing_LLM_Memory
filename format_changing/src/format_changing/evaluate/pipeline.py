"""CPU evaluation step for format_changing: scoring, transitions, contrasts, and cross-model tables."""

from __future__ import annotations

import json
from pathlib import Path

from shared_core.common.config import load_config, path
from shared_core.common.files import write_text_atomic
from shared_core.common.runs import (
    COMPLETE, STARTED, UpstreamError, check_settings, experiment_entry,
    finished_with_settings, new_compare_dir, new_run_dir, write_run_card,
)

from ..common.experiments import cell_tag, load_evaluate_experiment
from ..common.inputs import load_papers, load_popqa, popqa_texts, select_limit
from ..generate.results import load_shards
from .contrasts import compute_contrasts, multi_format_oracle_union, paper_transitions, popqa_transitions
from .external import load_popqa_combined_outside_greedy, load_starts_choice_greedy, reconcile_paper_external, reconcile_popqa_external
from .results import (
    CONTRASTS_FILE, CROSS_MODEL_CONTRAST_FILE, CROSS_MODEL_SUMMARY_FILE, CROSS_MODEL_TRANSITION_FILE,
    EXTERNAL_RECONCILIATION_FILE, ORACLE_UNION_FILE, PARSE_STATUS_FILE, POPQA_DIAG_BIBTEX_COLUMNS, POPQA_DIAG_BIBTEX_FILE,
    RECONCILIATION_FILE, STEP, STRATA_FILE, SUMMARY_FILE, TRANSITIONS_FILE, load_evaluate_run, run_readme,
)
from .scoring import score_paper_item, score_popqa_item
from .strata import (
    paper_blocks, paper_cohort_masks, paper_strata_masks, popqa_blocks, popqa_cohort_masks, popqa_strata_masks,
)
from .tables import (
    CONTRAST_COLUMNS, CROSS_MODEL_CONTRAST_COLUMNS, CROSS_MODEL_SUMMARY_COLUMNS, CROSS_MODEL_TRANSITION_COLUMNS,
    EXTERNAL_RECONCILIATION_COLUMNS, ORACLE_UNION_COLUMNS, PAPER_TRANSITION_COLUMNS, PARSE_STATUS_COLUMNS,
    POPQA_TRANSITION_COLUMNS, RECONCILIATION_COLUMNS, STRATA_COLUMNS, SUMMARY_COLUMNS, aggregate_cross_model,
    parse_status_rows, reconciliation_row, summarize_paper_cell, summarize_popqa_cell, write_csv,
)

_CROSS_CELL_KEYS = ("model", "model_revision", "chat_template_sha256", "inputs_sha256", "limit", "limit_strategy", "max_new_tokens", "batch_size", "decoding", "task")
_DIAG_BIBTEX_CELLS = frozenset(("bib0", "bib3", "bib3chat"))
_PAPER_CONTRAST_METRICS = ("recall", "coverage", "m", "h", "any", "f1")
_POPQA_CONTRAST_METRICS = ("main_correct",)
_EXT_META_KEYS = ("status", "reason", "runs", "input_file", "input_sha256")


def _load_and_verify_cells(exp: dict, item_ids: list[str]) -> tuple[dict[str, dict[str, dict]], list[str], dict]:
    """Load every requested cell via load_shards and enforce strict cross-cell parity."""
    task, expected_limit = exp["task"], exp["expected_limit"]
    rows_by_cell, upstream_runs = {}, []
    ref_shared = ref_commit = ref_inputs = ref_cell = None
    suite_guard = "minyan_popqa_diag" if task.startswith("popqa_diag") else ("track_b_popqa" if task == "popqa" else None)

    for cell in exp["cells"]:
        loaded = load_shards(
            cell_tag(exp["generate_tag"], cell, expected_limit), exp["shards"], exp["model"], item_ids,
            expected_task=task, expected_cell=cell, expected_limit=expected_limit, check_limit=True, verify_inputs=True,
        )
        shared = {k: loaded["settings"].get(k) for k in _CROSS_CELL_KEYS}
        if ref_shared is None:
            ref_shared, ref_commit, ref_inputs, ref_cell = shared, loaded["git_commit"], loaded["inputs"], cell
        else:
            if shared != ref_shared:
                diff = sorted(k for k in _CROSS_CELL_KEYS if shared.get(k) != ref_shared.get(k))
                raise UpstreamError(f"cells {ref_cell!r} and {cell!r} disagree on cross-cell settings: {diff}")
            if loaded["git_commit"] != ref_commit:
                raise UpstreamError(f"cells {ref_cell!r} and {cell!r} disagree on git_commit: {ref_commit!r} vs {loaded['git_commit']!r}")
            if loaded["inputs"] != ref_inputs:
                raise UpstreamError(f"cells {ref_cell!r} and {cell!r} disagree on inputs")
        if suite_guard is not None:
            bad = {r["suite"] for r in loaded["rows"].values() if r["suite"] != suite_guard}
            if bad:
                raise UpstreamError(f"cell {cell!r} mixes suite(s) {sorted(bad)} into {task}")
        if sorted(loaded["rows"]) != sorted(item_ids):
            raise UpstreamError(f"cell {cell!r} does not cover exact expected item_id set")
        rows_by_cell[cell] = loaded["rows"]
        upstream_runs.extend(loaded["runs"])
    return rows_by_cell, upstream_runs, ref_shared or {}


def _expected_identity(ref_shared: dict) -> tuple[str | None, str | None]:
    exp_rev = ref_shared.get("model_revision")
    return exp_rev, (ref_shared.get("chat_template_sha256") if exp_rev is not None else None)


def _write_tables(run_dir: Path, files: list[tuple[str, tuple[str, ...], list[dict]]]) -> list[str]:
    for fn, cols, rows in files:
        write_csv(run_dir / fn, cols, rows)
    return [fn for fn, _, _ in files]


def _score_paper(papers: list[dict], texts: list[str], finishes: list[str]) -> list[dict]:
    return [{**score_paper_item(p["gold"]["authors"], t, f, include_raw=True), "finish_reason": f} for p, t, f in zip(papers, texts, finishes, strict=True)]


def _mask_list(items: list[dict] | None, mask: list[bool]) -> list[dict] | None:
    return [x for x, keep in zip(items, mask, strict=True) if keep] if items is not None else None


def _evaluate_paper(exp: dict, run_dir: Path, settings: dict, ci_level: float) -> tuple[list[str], dict]:
    inputs_dir = path("data") / "inputs"
    papers_all = load_papers(inputs_dir, require_minyan=True)
    selected, _ = select_limit([{"item_id": p["paper_id"]} for p in papers_all], exp["expected_limit"], task="paper")
    sel_ids = [x["item_id"] for x in selected]
    by_id = {p["paper_id"]: p for p in papers_all}
    papers = [by_id[i] for i in sel_ids]

    rows_by_cell, upstream, ref_shared = _load_and_verify_cells(exp, sel_ids)
    exp_rev, exp_chat = _expected_identity(ref_shared)
    st = load_starts_choice_greedy(inputs_dir, exp["model"], sel_ids, expected_model_revision=exp_rev, expected_chat_template_sha256=exp_chat)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]), upstream_runs=upstream)

    gen_lists = {c: [rm[i] for i in sel_ids] for c, rm in rows_by_cell.items()}
    suite_by_cell = {c: gl[0]["suite"] for c, gl in gen_lists.items()}
    scores_by_cell = {c: _score_paper(papers, [g["extracted_answer"] for g in gl], [g["finish_reason"] for g in gl]) for c, gl in gen_lists.items()}
    baseline = "nl_chat_0" if "nl_chat_0" in scores_by_cell else None
    external_status: dict[str, dict] = {}
    ext_arms: list[tuple[str, list[dict] | None, str, str]] = []
    if exp["model"] == "qwen3-32b":
        sg = _score_paper(papers, [p["greedy_text"] for p in papers], [p["greedy_finish"] for p in papers])
        external_status["step1_stored_greedy"] = {"status": "available", "reason": "", "runs": []}
        ext_arms.append(("step1_stored_greedy", sg, "available", ""))
    external_status["starts_choice_greedy"] = {k: st[k] for k in _EXT_META_KEYS}
    st_scores = _score_paper(papers, [st["rows"][i]["text"] for i in sel_ids], [st["rows"][i]["finish_reason"] for i in sel_ids]) if st["status"] == "available" else None
    ext_arms.append(("starts_choice_greedy", st_scores, st["status"], st["reason"]))

    blocks, cohorts, strata = paper_blocks(papers), paper_cohort_masks(papers), paper_strata_masks(papers)
    summary_rows, strata_rows, trans_rows, contrast_rows = [], [], [], []
    parse_rows, recon_rows, union_rows, external_rows = [], [], [], []
    for cname, mask in cohorts.items():
        if not any(mask):
            continue
        sub_g = {c: _mask_list(gl, mask) for c, gl in gen_lists.items()}
        sub_s = {c: _mask_list(sl, mask) for c, sl in scores_by_cell.items()}
        parse_rows.extend(parse_status_rows(cname, sub_g))
        for cell, sl in sub_s.items():
            summary_rows.append(summarize_paper_cell(cell, suite_by_cell[cell], cname, sl))
            if baseline is not None:
                trans_rows.append(paper_transitions(sl, sub_s[baseline], cohort=cname, cell=cell, baseline=baseline))
                recon_rows.append(reconciliation_row(cname, cell, baseline, sl, sub_s[baseline]))
            for bname, arm, status, reason in ext_arms:
                external_rows.append(reconcile_paper_external(cname, cell, bname, sl, _mask_list(arm, mask), status=status, reason=reason))
        union_rows.append(multi_format_oracle_union("paper", sub_s, sub_s[baseline] if baseline else None, cohort=cname))
        contrast_rows.extend(compute_contrasts("paper", scores_by_cell, blocks, cohort=cname, mask=mask, metrics=_PAPER_CONTRAST_METRICS, n_boot=exp["n_boot"], seed=exp["seed"], ci_level=ci_level))
    for grp, val, mask in strata:
        if grp == "cohort" or not any(mask):
            continue
        label = f"{grp}={val}"
        for cell, sl in scores_by_cell.items():
            row = summarize_paper_cell(cell, suite_by_cell[cell], label, _mask_list(sl, mask))
            strata_rows.append({**{k: v for k, v in row.items() if k != "cohort"}, "stratum": label})
    tables = _write_tables(run_dir, [
        (SUMMARY_FILE, SUMMARY_COLUMNS, summary_rows), (STRATA_FILE, STRATA_COLUMNS, strata_rows),
        (TRANSITIONS_FILE, PAPER_TRANSITION_COLUMNS, trans_rows), (CONTRASTS_FILE, CONTRAST_COLUMNS, contrast_rows),
        (PARSE_STATUS_FILE, PARSE_STATUS_COLUMNS, parse_rows), (RECONCILIATION_FILE, RECONCILIATION_COLUMNS, recon_rows),
        (EXTERNAL_RECONCILIATION_FILE, EXTERNAL_RECONCILIATION_COLUMNS, external_rows),
        (ORACLE_UNION_FILE, ORACLE_UNION_COLUMNS, union_rows),
    ])
    return tables, external_status


def _diag_bib_summary(label: str, cell: str, sub_sl: list[dict]) -> dict:
    n_sub = len(sub_sl)
    no_sa = [s for s in sub_sl if not s["is_short_alias"]]
    echo = [s for s in sub_sl if s["is_question_echo"]]
    return {
        "stratum": label, "cell": cell, "n": n_sub,
        "extracted_correct": sum(s["main_correct"] for s in sub_sl) / n_sub,
        "parsed_bibtex_correct": sum(s["parsed_bibtex_correct"] for s in sub_sl) / n_sub,
        "raw_bibtex_correct": sum(s["raw_bibtex_correct"] for s in sub_sl) / n_sub,
        "refusal_rate": sum(s["is_refusal"] for s in sub_sl) / n_sub,
        "short_alias_excluded_correct": sum(s["main_correct"] for s in no_sa) / len(no_sa) if no_sa else None,
        "question_echo_correct": sum(s["main_correct"] for s in echo) / len(echo) if echo else None,
    }


def _evaluate_popqa(exp: dict, run_dir: Path, settings: dict, ci_level: float) -> tuple[list[str], dict]:
    task, inputs_dir = exp["task"], path("data") / "inputs"
    all_rows = load_popqa(inputs_dir)
    selected, _ = select_limit(popqa_texts(all_rows, author_only=(task == "popqa_diag_author")), exp["expected_limit"], task=task, popqa_rows=all_rows)
    sel_tids = [t["text_id"] for t in selected]
    tid_of_qid = {qid: t["text_id"] for t in selected for qid in t["qids"]}
    eval_rows = [r for r in all_rows if r["qid"] in tid_of_qid]

    rows_by_cell, upstream, ref_shared = _load_and_verify_cells(exp, sel_tids)
    exp_rev, exp_chat = _expected_identity(ref_shared)
    ext = ext_s = None
    external_status: dict[str, dict] = {}
    if task == "popqa" and exp["model"] == "qwen3-32b":
        ext = load_popqa_combined_outside_greedy(inputs_dir, exp["model"], sel_tids, expected_model_revision=exp_rev, expected_chat_template_sha256=exp_chat)
        external_status["popqa_15shot_combined_outside"] = {k: ext[k] for k in _EXT_META_KEYS}
        ext_s = [score_popqa_item(r, ext["rows"][tid_of_qid[r["qid"]]]) for r in eval_rows]
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]), upstream_runs=upstream)

    gen_lists = {c: [rm[tid_of_qid[r["qid"]]] for r in eval_rows] for c, rm in rows_by_cell.items()}
    suite_by_cell = {c: gl[0]["suite"] for c, gl in gen_lists.items()}
    scores_by_cell = {
        c: [{**score_popqa_item(r, g["extracted_answer"], trimmed_text=g["trimmed_text"], cell=c,
                                is_diag_bibtex=(task.startswith("popqa_diag") and c in _DIAG_BIBTEX_CELLS)),
             "finish_reason": g["finish_reason"]} for r, g in zip(eval_rows, gl, strict=True)]
        for c, gl in gen_lists.items()
    }
    b_name = "chat0" if task.startswith("popqa_diag") else "nl_chat_0"
    baseline = b_name if b_name in scores_by_cell else None
    blocks, cohorts, strata = popqa_blocks(eval_rows), popqa_cohort_masks(eval_rows), popqa_strata_masks(eval_rows)

    summary_rows, strata_rows, trans_rows, contrast_rows = [], [], [], []
    parse_rows, union_rows, diag_bib_rows, external_rows = [], [], [], []
    for cname, mask in cohorts.items():
        if not any(mask):
            continue
        sub_g = {c: _mask_list(gl, mask) for c, gl in gen_lists.items()}
        sub_s = {c: _mask_list(sl, mask) for c, sl in scores_by_cell.items()}
        parse_rows.extend(parse_status_rows(cname, sub_g))
        for cell, sl in sub_s.items():
            row = summarize_popqa_cell(cell, suite_by_cell[cell], cname, sl)
            summary_rows.append({**{k: v for k, v in row.items() if k != "stratum"}, "cohort": cname})
            if baseline is not None:
                trans_rows.append(popqa_transitions(sl, sub_s[baseline], stratum=cname, cell=cell, baseline=baseline))
            if ext is not None and ext_s is not None:
                external_rows.append(reconcile_popqa_external(cname, cell, "popqa_15shot_combined_outside", sl, _mask_list(ext_s, mask), status=ext["status"], reason=ext["reason"]))
        union_rows.append(multi_format_oracle_union("popqa", sub_s, sub_s[baseline] if baseline else None, cohort=cname))
        contrast_rows.extend(compute_contrasts(task, scores_by_cell, blocks, cohort=cname, mask=mask, metrics=_POPQA_CONTRAST_METRICS, n_boot=exp["n_boot"], seed=exp["seed"], ci_level=ci_level))

    for grp, val, mask in strata:
        if not any(mask):
            continue
        label = f"{grp}={val}"
        for cell, sl in scores_by_cell.items():
            sub_sl = _mask_list(sl, mask)
            strata_rows.append(summarize_popqa_cell(cell, suite_by_cell[cell], label, sub_sl))
            if grp == "subset" and val == "non_author" and baseline is not None:
                trans_rows.append(popqa_transitions(sub_sl, _mask_list(scores_by_cell[baseline], mask), stratum=label, cell=cell, baseline=baseline))
            if grp == "subset" and task.startswith("popqa_diag") and cell in _DIAG_BIBTEX_CELLS:
                diag_bib_rows.append(_diag_bib_summary(label, cell, sub_sl))

    files = [
        (SUMMARY_FILE, SUMMARY_COLUMNS, summary_rows), (STRATA_FILE, STRATA_COLUMNS, strata_rows),
        (TRANSITIONS_FILE, POPQA_TRANSITION_COLUMNS, trans_rows), (CONTRASTS_FILE, CONTRAST_COLUMNS, contrast_rows),
        (PARSE_STATUS_FILE, PARSE_STATUS_COLUMNS, parse_rows), (ORACLE_UNION_FILE, ORACLE_UNION_COLUMNS, union_rows),
    ]
    if ext is not None:
        files.append((EXTERNAL_RECONCILIATION_FILE, EXTERNAL_RECONCILIATION_COLUMNS, external_rows))
    if diag_bib_rows:
        files.append((POPQA_DIAG_BIBTEX_FILE, POPQA_DIAG_BIBTEX_COLUMNS, diag_bib_rows))
    return _write_tables(run_dir, files), external_status


def _run_cross_model(exp: dict) -> Path:
    loaded = [load_evaluate_run(ref) for ref in exp["evaluate_runs"]]
    tasks = {r["card"]["settings"]["task"] for r in loaded}
    if "cross_model" in tasks or len(tasks) != 1:
        raise UpstreamError(f"cross_model requires a single non-cross_model task, got {sorted(tasks)}")
    limits = {r["card"]["settings"].get("expected_limit") for r in loaded}
    if len(limits) != 1:
        raise UpstreamError(f"cross_model refuses to mix expected_limit values: {sorted(limits, key=str)}")
    models = [r["card"]["settings"].get("model") for r in loaded]
    if len(set(models)) != len(models):
        raise UpstreamError(f"cross_model refuses duplicate model entries: {models}")
    settings = {"task": "cross_model", "source_task": next(iter(tasks)), "expected_limit": next(iter(limits)), "evaluate_runs": exp["evaluate_runs"]}
    run_dir = new_compare_dir(STEP, exp["tag"])
    if finished_with_settings(run_dir, settings):
        return run_dir
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]), upstream_runs=exp["evaluate_runs"])
    agg = aggregate_cross_model([(r["card"]["settings"]["model"], r["tables"]) for r in loaded])
    written = _write_tables(run_dir, [
        (CROSS_MODEL_SUMMARY_FILE, CROSS_MODEL_SUMMARY_COLUMNS, agg["cross_model_summary"]),
        (CROSS_MODEL_CONTRAST_FILE, CROSS_MODEL_CONTRAST_COLUMNS, agg["cross_model_contrasts"]),
        (CROSS_MODEL_TRANSITION_FILE, CROSS_MODEL_TRANSITION_COLUMNS, agg["cross_model_transitions"]),
    ])
    card = write_run_card(run_dir, written_tables=written)
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), "task": "cross_model"}))
    return run_dir


def run_evaluate(exp_name: str | Path) -> Path:
    """Run CPU evaluation for one model/task or aggregate across completed evaluate runs."""
    exp = load_evaluate_experiment(exp_name)
    if exp["task"] == "cross_model":
        return _run_cross_model(exp)
    ci_level = float(load_config()["evaluate"]["ci_level"])
    settings = {k: exp[k] for k in ("task", "model", "generate_tag", "shards", "cells", "expected_limit", "n_boot", "seed")}
    settings["ci_level"] = ci_level
    run_dir = new_run_dir(STEP, exp["model"], exp["tag"])
    if finished_with_settings(run_dir, settings):
        return run_dir
    check_settings(run_dir, settings)
    tables, ext_status = _evaluate_paper(exp, run_dir, settings, ci_level) if exp["task"] == "paper" else _evaluate_popqa(exp, run_dir, settings, ci_level)
    card = write_run_card(run_dir, written_tables=tables, external_baselines=ext_status)
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(json.dumps({"run": str(run_dir), "task": exp["task"], "tables": tables}))
    return run_dir
