"""Step 3 of gen-select (gen_select/docs/designdoc.md), GPU: for every paper of a complete Step 2 run, its top lists of
one ranking rule as a multiple-choice question (question.py), asked in every order of the options; per order the
letter probabilities (one forward pass, shared_core.llm.scoring) and a greedy answer (shared_core.llm.generation) are
recorded; then each paper's two picks (picks.py). Nothing is scored here (Step 4).

``run_select`` reads the experiment file (every key required), brings the Step 2 run's file here when it lives on
Hugging Face only (common/fetch.py), checks it (complete, the same model, the rule among its rules, its papers file the
one named here), opens the run folder ``data/runs/select/<date>_<model>_<tag>/`` and asks the questions in batches of
``batch_size`` rows, resumable by batch (common/batches.py), each row checked against results.CHOICE_COLUMNS; then it
writes picks.jsonl (one row per paper, through a temporary file), completes the run (rows written equal the orders
planned) and compresses both files last.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from shared_core.authorship.papers import load_papers
from shared_core.common.config import ConfigError, path
from shared_core.common.files import (compress_jsonl, iter_jsonl_resume, jsonl_line, sha256_file, stored_path,
                                      temp_file_for)
from shared_core.common.runs import (STARTED, RunConfigError, UpstreamError, check_settings, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, resolve_run,
                                     run_ref, write_run_card)
from shared_core.llm.generation import generate_batch
from shared_core.llm.loading import IDENTITY_KEYS
from shared_core.llm.scoring import letter_readout_batch

from ..common.answer_run import finish_run, model_for_run
from ..common.batches import append_batches, plan_batches
from ..common.experiment import load_experiment
from ..common.fetch import complete_run_here
from ..common.rows import check_row
from ..group.rankings import RANKINGS
from ..group.results import GROUPS_FILE, STEP as GROUP_STEP, iter_groups
from .picks import pick_of
from .question import LETTERS, PROMPT_FILE, options_of, orders, question_prompt, parse_letter
from .results import CHOICE_COLUMNS, CHOICES_FILE, PICK_COLUMNS, PICKS_FILE, STEP, run_readme

KEYS = ("description", "step", "model", "tag", "group_run", "rule", "papers", "n_options", "batch_size",
        "max_new_tokens")
TOP_TOKENS = 5                                   # next tokens kept per order (results.CHOICE_COLUMNS top_tokens)


def load_select_experiment(name: str | Path) -> dict:
    """The settings of a select experiment file; ``rule`` one of group/rankings, ``n_options`` 2 to 8."""
    exp = load_experiment(name, STEP, KEYS, ("n_options", "batch_size", "max_new_tokens"))
    if exp["rule"] not in RANKINGS:
        raise ConfigError(f"{exp['file'].name}: rule must be one of {sorted(RANKINGS)}, got {exp['rule']!r}")
    if not 2 <= exp["n_options"] <= len(LETTERS):
        raise ConfigError(f"{exp['file'].name}: n_options must be 2 to {len(LETTERS)}, got {exp['n_options']}")
    return exp


def paper_options(group_run: str, rule: str, n: int) -> list[tuple[str, int, list[dict]]]:
    """Every paper of the Step 2 run, in its order: (paper id, its number of lists, its options)."""
    return [(g["paper_id"], len(g["lists"]), options_of(g, rule, n)) for g in iter_groups(group_run)]


def check_group_run(exp: dict, papers_file: Path) -> None:
    """The Step 2 run fits this experiment: its file here (fetched if needed), the same model, the rule among its
    rules, and its sample run made from the papers file named here."""
    d = complete_run_here(exp["group_run"], GROUP_STEP, GROUPS_FILE)
    s = (read_run_card(d) or {}).get("settings") or {}
    if s.get("model") != exp["model"]:
        raise UpstreamError(f"{exp['group_run']} was made with {s.get('model')!r}, this run names {exp['model']!r}")
    if exp["rule"] not in (s.get("rankings") or []):
        raise UpstreamError(f"{exp['group_run']} ranked by {s.get('rankings')}, not by {exp['rule']!r}")
    sample = (read_run_card(resolve_run(s["sample_run"])) or {}).get("settings") or {}
    if sample.get("papers_sha256") != sha256_file(papers_file):
        raise UpstreamError(f"{s['sample_run']} was made from another papers file than {papers_file.name}")


def answered_rows(model, tokenizer, papers: dict, n: int, max_new_tokens: int, b: int, batch: list) -> list[dict]:
    """The rows of one batch of (paper id, its options, order k): letter readout and greedy answer per row."""
    prompts, shown = [], []
    for pid, opts, k in batch:
        idx = orders(len(opts))[k]
        shown.append([opts[i]["list_id"] for i in idx])
        prompts.append(question_prompt(tokenizer, papers[pid]["title"], papers[pid]["year"],
                                       [opts[i]["shown_text"] for i in idx]))
    reads = letter_readout_batch(model, tokenizer, prompts, LETTERS[:n], batch_size=len(prompts), top_k=TOP_TOKENS)
    answers = generate_batch(model, tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=len(prompts))
    rows = []
    for (pid, opts, k), ids, read, ans in zip(batch, shown, reads, answers):
        letters = LETTERS[:len(opts)]
        probs = {L: read.probs[L] for L in letters}
        rows.append({"paper_id": pid, "order": k, "batch_index": b, "letters": list(letters), "shown": ids,
                     "letter_probs": probs, "letter_mass": sum(probs.values()),
                     "token_probs": {t: v for t, v in read.token_probs.items() if t.strip() in letters},
                     "top_tokens": read.top_tokens, "prob_letter": max(probs, key=probs.get),
                     "generated_text": ans.text, "generated_letter": parse_letter(ans.text, letters),
                     "finish_reason": ans.finish_reason})
    return rows


def write_picks(run_dir: Path, options: list[tuple[str, int, list[dict]]]) -> int:
    """picks.jsonl from the run's answered orders (picks.py), one row per paper; returns the rows written."""
    rows = defaultdict(list)
    for r in iter_jsonl_resume(run_dir / CHOICES_FILE):
        rows[r["paper_id"]].append(r)
    out, tmp = run_dir / PICKS_FILE, temp_file_for(run_dir / PICKS_FILE)
    with open(tmp, "w", encoding="utf-8") as f:
        for pid, n_lists, opts in options:
            ids = [o["list_id"] for o in opts]
            line = {"paper_id": pid, "n_lists": n_lists, "options": ids, **pick_of(ids, rows.get(pid, []))}
            f.write(jsonl_line(check_row(line, PICK_COLUMNS, f"{PICKS_FILE} (select)")))
    tmp.replace(out)
    return len(options)


def run_select(exp_name: str | Path, tag: str | None = None, accept_code_change: str | None = None, model=None,
               tokenizer=None) -> Path:
    """Step 3 for the experiment file ``exp_name``. ``model``/``tokenizer``: an already loaded model (the tests' tiny
    one); else the experiment's model is loaded. Returns the run folder."""
    exp = load_select_experiment(exp_name)
    papers_file = path("data").joinpath("inputs", exp["papers"])
    check_group_run(exp, papers_file)
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    options = paper_options(exp["group_run"], exp["rule"], exp["n_options"])
    settings = {"model": exp["model"], "group_run": exp["group_run"], "rule": exp["rule"],
                "n_options": exp["n_options"], "batch_size": exp["batch_size"], "max_new_tokens": exp["max_new_tokens"],
                "prompt_file": file_entry(PROMPT_FILE)["file"], "prompt_sha256": sha256_file(PROMPT_FILE),
                "papers_file": file_entry(papers_file)["file"], "papers_sha256": sha256_file(papers_file),
                "n_papers": len(options)}
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        if (run_dir / PICKS_FILE).exists():                       # stopped between COMPLETE and the compression
            compress_jsonl(run_dir / PICKS_FILE)
        if (run_dir / CHOICES_FILE).exists():
            compress_jsonl(run_dir / CHOICES_FILE)
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)
    items = [(pid, opts, k) for pid, _, opts in options if len(opts) >= 2 for k in range(len(opts))]
    write_run_card(run_dir, status=STARTED, settings={**(read_run_card(run_dir) or {}).get("settings", {}), **settings},
                   **experiment_entry(exp["file"]), inputs=[file_entry(papers_file), file_entry(PROMPT_FILE),
                   file_entry(stored_path(resolve_run(exp["group_run"]) / GROUPS_FILE))],
                   expected={STEP: len(items)}, compressed=True, upstream_runs=[exp["group_run"]])
    model, tokenizer = model_for_run(run_dir, exp["model"], settings, model, tokenizer)
    papers = {p["paper_id"]: p for p in load_papers(papers_file)}
    missing = [pid for pid, _, _ in options if pid not in papers]
    if missing:
        raise RunConfigError(f"{len(missing)} papers of {exp['group_run']} are not in {papers_file.name}: {missing[:3]}")
    append_batches(run_dir / CHOICES_FILE, plan_batches(items, exp["batch_size"]), lambda it: (it[0], it[2]),
                   lambda b, batch: answered_rows(model, tokenizer, papers, exp["n_options"], exp["max_new_tokens"],
                                                  b, batch),
                   STEP, CHOICE_COLUMNS, row_key=lambda r: (r["paper_id"], r["order"]))
    write_picks(run_dir, options)
    finish_run(STEP, run_dir, CHOICES_FILE, True, run_readme)
    compress_jsonl(run_dir / PICKS_FILE)
    return run_dir
