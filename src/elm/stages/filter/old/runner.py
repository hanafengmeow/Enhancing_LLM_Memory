"""The resumable runner of the old filter path (the 10/5 runs; scripts/filter/run_local.py --old-path and
run_openrouter.py): which questions to ask, asking them, one JSON line per answer.

For every candidate paper (data/prepared/) the model gets
  * one 4-option MC question per MC mode, each ``filter.n_shuffles`` times
    with shuffled options (random_field, same_field_swap, the no_title control
    and collaborator_swap; a mode without its file is skipped), and
  * the open question with greedy decoding, scored with the shared scorer.

``run_filter`` builds the list of questions (paper x mode x shuffle, plus the
open question), skips what the run folder already holds, calls the backend
(sequentially or in a thread pool) and appends one JSON line per answer.
``filter_settings`` is what defines one run's configuration.
"""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from ....authorship.metrics.recall import Scorer
from ....authorship.papers import PAPERS_FILE, load_candidate_papers
from ....authorship.questions import mc_question_text, mc4, mc4_no_title, open as open_question
from ....authorship.questions.mc4 import LETTERS4, shuffle_order
from ....common import runs
from ....common.config import load_config, prepared_dir, prompt_path
from ....common.files import nan_to_none, read_jsonl, sha256_file
from ...prepare.results import load_mc_items
from ..results import MC_FILE, OPEN_FILE, STAGE

# The prompt files that define a filter run (their sha256 is part of the settings).
PROMPT_FILES = (open_question.PROMPT_FILE, mc4.PROMPT_FILE, mc4_no_title.PROMPT_FILE)


# ── the runner ───────────────────────────────────────────────────────────────

def run_filter(backend, run_dir: str | Path | None = None, limit: int | None = None,
               resume: bool = True, n_workers: int = 1, modes: list[str] | None = None,
               tag: str | None = None, n_shuffles: int | None = None, card_fields: dict | None = None) -> Path:
    """Ask every paper the MC questions (shuffled) and the open question.

    Writes ``mc_results.jsonl`` and ``open_results.jsonl`` into the run folder,
    flushing after every line. The run folder is ``run_dir`` if given, else
    ``data/runs/filter/<today>_<model>_<tag>/`` where ``tag`` defaults to
    ``full`` (or ``smoke<N>`` with ``limit=N``). The same date, model and tag
    give the same folder, so the same command continues the run. If the folder
    already holds a run with other settings (``run.json``), a
    ``runs.RunConfigError`` is raised: use a new tag. With
    ``resume=True`` the (paper, mode, shuffle) triples and the papers already
    in the files are skipped. ``limit`` keeps only N papers evenly spaced
    through the list, so a smoke test touches low, middle and high citation
    bins (the full run later skips them, they are done). ``n_workers > 1`` sends
    requests in parallel (OpenRouter); the local backend should stay at 1.
    ``modes`` restricts the MC modes (default: all of ``prepare.mc_modes``);
    modes without a file are skipped, and can be added later by running again
    (resume is per paper/mode/shuffle). ``n_shuffles`` defaults to
    ``filter.n_shuffles``; ``card_fields`` are written into run.json (e.g. the experiment file).
    """
    cfg = load_config()
    known = list(cfg["prepare"]["mc_modes"])
    if modes:
        unknown = [m for m in modes if m not in known]
        if unknown:
            raise ValueError(f"unknown MC mode(s) {unknown}; choose from {known}")
    modes = list(modes) if modes else known
    n_shuffles = int(n_shuffles or cfg["filter"]["n_shuffles"])
    seed = cfg["seed"]

    model_id = getattr(backend, "model_id", backend.name)
    if run_dir:
        out_dir = Path(run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = runs.new_run_dir(STAGE, model_id, tag or runs.default_tag(limit))
    settings = filter_settings(backend, limit, n_shuffles)
    runs.check_settings(out_dir, settings)
    if not (out_dir / runs.RUN_CARD).exists():
        runs.write_run_card(out_dir, date=runs.today(), step=STAGE, backend=settings["backend"],
                            model=settings["model"], settings=settings, status="started", **(card_fields or {}))
    elif card_fields:
        runs.write_run_card(out_dir, **card_fields)
    mc_path, open_path = out_dir / MC_FILE, out_dir / OPEN_FILE

    papers = load_candidate_papers(limit)
    items = load_mc_items(modes)
    modes = [m for m in modes if m in items]
    scorer = Scorer()

    done_mc, done_open = set(), set()
    if resume:
        done_mc = {(r["paper_id"], r["mode"], r["shuffle"]) for r in read_jsonl(mc_path)}
        done_open = {r["paper_id"] for r in read_jsonl(open_path)}

    # One task = one request. Each carries everything needed to write its line.
    tasks = []
    for p in papers:
        for mode in modes:
            item = items[mode].get(p["paper_id"])
            if item is None:      # this mode has no question for this paper (yet)
                continue
            for k in range(n_shuffles):
                if (p["paper_id"], mode, k) in done_mc:
                    continue
                order = shuffle_order(seed, p["paper_id"], mode, k, item["correct_index"])
                shown = [item["options"][i] for i in order]
                tasks.append({
                    "kind": "mc", "paper": p, "mode": mode, "shuffle": k, "order": order,
                    "correct_label": LETTERS4[order.index(item["correct_index"])],
                    "question": mc_question_text(mode, p, shown),
                })
        if p["paper_id"] not in done_open:
            tasks.append({"kind": "open", "paper": p})

    print(f"[filter] MC modes: {modes}")
    print(f"[filter] {backend.name}: {len(papers)} papers, {len(tasks)} requests to run "
          f"({len(done_mc)} MC lines and {len(done_open)} open lines already done) -> {out_dir}")

    def call(task):
        if task["kind"] == "mc":
            return backend.mc(task["question"])
        return backend.open(task["paper"]["title"], task["paper"]["year"])

    def write(task, answer, f_mc, f_open):
        p = task["paper"]
        if task["kind"] == "mc":
            probs, chosen = answer["probs"], answer["chosen"]
            rec = {
                "paper_id": p["paper_id"], "mode": task["mode"], "shuffle": task["shuffle"],
                "order": task["order"], "correct_label": task["correct_label"],
                "probs": probs, "chosen": chosen,
                "correct": int(chosen == task["correct_label"]),
                "prob_correct": probs[task["correct_label"]] if probs else None,
                "answer_text": answer["answer_text"],
                "provider": answer.get("provider"), "cache_key": answer.get("cache_key"),
            }
            f_mc.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_mc.flush()
        else:
            info = answer if isinstance(answer, dict) else {"text": answer}
            s = scorer.score(p["authors"], info["text"])
            rec = {
                "paper_id": p["paper_id"], "citation_bin": p["citation_bin"],
                "generated_text": info["text"],
                "provider": info.get("provider"), "cache_key": info.get("cache_key"),
                "m": s["m"], "h": s["h"], "u": s["u"],
                "hr2": s["hr2"], "hr4": s["hr4"], "hr5": s["hr5"],
                "perfect": s["perfect"], "n_names": s["n_names"],
                "matched": s["matched"], "hallucinated": s["hallucinated"],
                "unretrieved": s["unretrieved"],
            }
            f_open.write(json.dumps(nan_to_none(rec), ensure_ascii=False) + "\n")
            f_open.flush()

    n_failed = 0
    stats = {"mc": 0, "mc_no_letter": 0, "open": 0, "open_empty": 0}

    def handle(task, answer, f_mc, f_open):
        write(task, answer, f_mc, f_open)
        if task["kind"] == "mc":
            stats["mc"] += 1
            stats["mc_no_letter"] += answer["chosen"] is None
        else:
            stats["open"] += 1
            text = answer["text"] if isinstance(answer, dict) else answer
            stats["open_empty"] += not (text or "").strip()

    with open(mc_path, "a", encoding="utf-8") as f_mc, open(open_path, "a", encoding="utf-8") as f_open:
        if n_workers <= 1:
            for task in tqdm(tasks, desc=f"filter {backend.name}"):
                handle(task, call(task), f_mc, f_open)
        elif tasks:
            from ....llm.openrouter import run_many
            # The first request runs alone: a wrong key, no credit or a wrong
            # model id stops the run here with one clear error.
            handle(tasks[0], call(tasks[0]), f_mc, f_open)
            rest = tasks[1:]
            jobs = [(lambda t=t: call(t)) for t in rest]
            for i, result in run_many(jobs, n_workers=n_workers, desc=f"filter {backend.name}"):
                if isinstance(result, Exception):
                    n_failed += 1
                    print(f"[filter] FAILED {rest[i]['kind']} for {rest[i]['paper']['paper_id']}: {result}")
                    continue
                handle(rest[i], result, f_mc, f_open)

    if n_failed:
        print(f"[filter] {n_failed} requests failed; run again with resume=True to retry them.")
    # Empty answers usually mean the model spent its tokens on hidden
    # "thinking" (the reasoning switch was not applied). Say so loudly.
    if stats["mc"] and stats["mc_no_letter"] / stats["mc"] > 0.05:
        print(f"[filter] WARNING: {stats['mc_no_letter']} of {stats['mc']} MC answers had no letter A-D "
              f"(counted as wrong). Look at 'answer_text' in {mc_path.name}: if it is empty, the model "
              "is probably still thinking and these results should not be trusted.")
    if stats["open"] and stats["open_empty"] / stats["open"] > 0.05:
        print(f"[filter] WARNING: {stats['open_empty']} of {stats['open']} open answers were empty. "
              "The model is probably still thinking; these results should not be trusted.")
    return out_dir


# ── what defines one run's configuration ─────────────────────────────────────


def filter_settings(backend, limit: int | None, n_shuffles: int | None = None) -> dict:
    """What defines one filter configuration. Two runs with different
    settings never share a folder. (The list of MC modes is NOT part of it:
    a mode can be added to a run later.)"""
    cfg = load_config()
    base = backend.settings() if hasattr(backend, "settings") else {"backend": backend.name, "model": backend.name}
    papers_file = prepared_dir() / PAPERS_FILE
    return {
        **base,
        "limit": limit,
        "n_shuffles": int(n_shuffles or cfg["filter"]["n_shuffles"]),
        "seed": cfg["seed"],
        "papers_sha256": sha256_file(papers_file) if papers_file.exists() else None,
        "prompts_sha256": {f: sha256_file(prompt_path(f)) for f in PROMPT_FILES},
    }
