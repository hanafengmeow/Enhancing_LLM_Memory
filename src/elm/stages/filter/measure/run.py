"""Asking the questions of the measure path (plan v3 step 1; GPU): the open question for every paper
in left-padded batches, scored with the metric panel; the "team" multiple choice in its stored orders
(the true list once in each position), the letter probabilities read in one forward pass per order,
and, with kind "team_b", the second draw of the false lists for the sampled papers that have an item
(the same orders, rows marked by their kind); and an optional noise re-run of some papers at another
batch size (the batch that an answer came from is the only thing that changes, so a changed text is
batching noise). One JSON line per answer, appended as soon as its batch is done; a stopped run
continues where it was, per kind (a torn last line is dropped and redone). The old
one-question-at-a-time runner stays in ../runner.py; the summary of a measure run is report.py next to
this file.
"""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from ....authorship.metrics.panel import panel
from ....authorship.names import cap_words, initial_surname, shown_names
from ....authorship.papers import PAPERS_FILE, load_candidate_papers
from ....authorship.questions import mc4, open as open_question
from ....authorship.questions.mc4 import LETTERS4, mc4_text, mc_messages
from ....authorship.questions.open import open_messages
from ....common import runs
from ....common.config import ConfigError, load_config, prepared_dir, prompt_path
from ....common.files import nan_to_none, read_jsonl, read_jsonl_resume, sha256_file, spaced_indexes
from ....llm.chat import render_chat, thinking_of
from ....llm.generation import generate_batch
from ....llm.scoring import letter_probs_batch
from ...prepare.results import (load_mc_coauthor, load_mc_team, load_mc_team_b, mc_coauthor_file, mc_team_b_file,
                                mc_team_file)
from ..results import MC_FILE, MC_KIND_COAUTHOR, MC_KIND_TEAM, MC_KIND_TEAM_B, MEASURE_MODE, NOISE_FILE, OPEN_FILE, STAGE

PROMPT_FILES = (open_question.PROMPT_FILE, mc4.PROMPT_FILE)   # their sha256 is part of the settings
DEFAULT_BATCH_SIZE, DEFAULT_MC_BATCH_SIZE, DEFAULT_NOISE_BATCH_SIZE = 8, 32, 1   # the experiment file sets them
# A mean letter mass below base.yaml -> label.letter_mass_min is printed as a WARNING (the label stage
# counts such orders as not correct); the one definition of that threshold is base.yaml's.

# The multiple-choice kinds: the loader and the file of their items in data/prepared/. A kind is asked for the
# papers that have an item (team: every paper; team_b: the second draw's sample; coauthor: the papers that can
# have one, not single-author papers or those without enough co-authors).
KINDS = {MC_KIND_TEAM: (load_mc_team, mc_team_file), MC_KIND_TEAM_B: (load_mc_team_b, mc_team_b_file),
         MC_KIND_COAUTHOR: (load_mc_coauthor, mc_coauthor_file)}


def run_measure(model, tokenizer, hf_id: str, run_dir: str | Path | None = None, limit: int | None = None,
                tag: str | None = None, resume: bool = True, kinds=(MC_KIND_TEAM,), n_orders: int | None = None,
                batch_size: int | None = None, mc_batch_size: int | None = None, noise_rerun: int | None = 0,
                noise_batch_size: int | None = None, max_new_tokens: int | None = None,
                card_fields: dict | None = None) -> Path:
    """Answer the open question for every candidate paper (``limit``: N evenly spaced), ask each kind's
    multiple choice (for the papers that have an item of that kind) in its first ``n_orders`` stored
    orders (default: all four), then re-answer ``noise_rerun`` evenly spaced papers at
    ``noise_batch_size``. Writes open_results.jsonl,
    mc_results.jsonl and open_results_noise.jsonl into the run folder (``run_dir``, else
    data/runs/filter/<today>_<model>_<tag>/) and the run card with the counts expected; the summary
    is measure_report.summarize_measure. The same folder with other settings is refused."""
    cfg = load_config()
    kinds = list(kinds or [MC_KIND_TEAM])
    unknown = [k for k in kinds if k not in KINDS]
    if unknown:
        raise ConfigError(f"unknown multiple-choice kind(s) {unknown}; choose from {list(KINDS)}")
    batch_size = int(batch_size or DEFAULT_BATCH_SIZE)
    mc_batch_size = int(mc_batch_size or DEFAULT_MC_BATCH_SIZE)
    noise_batch_size = int(noise_batch_size or DEFAULT_NOISE_BATCH_SIZE)
    noise_rerun = int(noise_rerun or 0)
    max_new_tokens = int(max_new_tokens or cfg["model"]["max_new_tokens"])

    papers = load_candidate_papers(limit)
    items = {k: KINDS[k][0]() for k in kinds}
    missing = [k for k, its in items.items() if not its]
    if missing:
        raise ConfigError(f"no items for kind(s) {missing}: build them first (scripts/prepare/build_team_items.py; "
                          "coauthor: scripts/prepare/build_coauthor_items.py)")
    n_orders = orders_to_ask(items, n_orders)

    out_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, hf_id, tag or runs.default_tag(limit))
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = measure_settings(hf_id, limit, kinds, n_orders, batch_size, mc_batch_size, noise_rerun,
                                noise_batch_size, max_new_tokens)
    runs.check_settings(out_dir, settings)
    expected = {"open": len(papers), "noise": min(noise_rerun, len(papers)),
                "mc": {k: n_orders * sum(p["paper_id"] in its for p in papers) for k, its in items.items()}}
    fields = {**(card_fields or {}), "expected": expected}
    if runs.read_run_card(out_dir):
        runs.write_run_card(out_dir, **fields)
    else:
        runs.write_run_card(out_dir, date=runs.today(), step=STAGE, backend="local", model=hf_id, settings=settings,
                            status="started", **fields)
    print(f"[filter] measure: {len(papers)} papers; kinds {kinds} x {n_orders} orders; open batch {batch_size}, "
          f"multiple-choice batch {mc_batch_size}; noise re-run {expected['noise']} papers at batch "
          f"{noise_batch_size} -> {out_dir}")

    answer_open(model, tokenizer, out_dir / OPEN_FILE, papers, batch_size, max_new_tokens, resume)
    for kind in kinds:
        ask_mc(model, tokenizer, out_dir / MC_FILE, papers, kind, items[kind], n_orders, mc_batch_size, resume,
               letter_mass_min=float(cfg["label"]["letter_mass_min"]))
    if expected["noise"]:
        rerun_open(model, tokenizer, out_dir, papers, noise_rerun, noise_batch_size, max_new_tokens, resume)
    return out_dir


# ── the open question ────────────────────────────────────────────────────────

def answer_open(model, tokenizer, path: Path, papers: list[dict], batch_size: int, max_new_tokens: int,
                resume: bool = True, first: dict[str, str] | None = None) -> int:
    """Greedy answers for the papers not yet in ``path``, ``batch_size`` prompts per left-padded batch,
    one line per paper after each batch. ``batch_id`` numbers the batches of the file (continued on a
    resume). With ``first`` (the main file's answers, noise re-run) each row also says whether the
    text ``changed``. Returns the number of papers answered now."""
    done = read_jsonl_resume(path) if resume else []
    have = {r["paper_id"] for r in done}
    todo = [p for p in papers if p["paper_id"] not in have]
    batch_id = max((int(r["batch_id"]) for r in done), default=-1) + 1
    print(f"[filter] {path.name}: {len(todo)} papers to answer ({len(have)} done)")
    with open(path, "a", encoding="utf-8") as f:
        for b in tqdm(range(0, len(todo), batch_size), desc=f"open answers ({path.name})", unit="batch"):
            part = todo[b:b + batch_size]
            prompts = [render_chat(tokenizer, open_messages(p["title"], p["year"])) for p in part]
            answers = generate_batch(model, tokenizer, prompts, max_new_tokens, batch_size=batch_size)
            for p, g in zip(part, answers):
                row = open_row(p, g, batch_id)
                if first is not None:
                    row["changed"] = int(g.text != first.get(p["paper_id"]))
                f.write(json.dumps(nan_to_none(row), ensure_ascii=False) + "\n")
            f.flush()
            batch_id += 1
    return len(todo)


def open_row(paper: dict, answer, batch_id: int) -> dict:
    """One line of open_results.jsonl (MEASURE_OPEN_KEYS): the answer, how it stopped, the metric panel,
    and the first name the model wrote in the shared format (None when it wrote no name; the first parsed
    name is cut to OWN_NAME_MAX_WORDS words first, ``names.cap_words``, so a sentence written before the
    first ";" cannot become a long "name")."""
    s = panel(paper["authors"], answer.text, answer.finish_reason)
    names = s["names"]
    return {"paper_id": paper["paper_id"], "generated_text": answer.text, "finish_reason": answer.finish_reason,
            "n_tokens": answer.n_tokens, "parse_class": s["parse_class"], "names": names,
            "m": s["m"], "h": s["h"], "u": s["u"], "hr2": s["hr2"], "fa1": s["fa1"],
            "first_is_any_true": s["first_is_any_true"], "exact": s["exact"], "n_names": s["n_names"],
            "own_first_name": initial_surname(cap_words(names[0])) if names else None, "batch_id": batch_id}


def rerun_open(model, tokenizer, out_dir: Path, papers: list[dict], n: int, batch_size: int, max_new_tokens: int,
               resume: bool = True) -> int:
    """The noise re-run: ``n`` papers evenly spaced through ``papers`` answered again at ``batch_size``
    into open_results_noise.jsonl, each row with ``changed`` against the main file's answer."""
    first = {r["paper_id"]: r["generated_text"] for r in read_jsonl(out_dir / OPEN_FILE)}
    chosen = [papers[i] for i in spaced_indexes(len(papers), n)]
    missing = [p["paper_id"] for p in chosen if p["paper_id"] not in first]
    if missing:
        raise RuntimeError(f"noise re-run: {len(missing)} papers have no first answer in {OPEN_FILE} (run the open question first)")
    return answer_open(model, tokenizer, out_dir / NOISE_FILE, chosen, batch_size, max_new_tokens, resume, first=first)


# ── the multiple choice ──────────────────────────────────────────────────────

def orders_to_ask(items: dict[str, dict[str, dict]], n_orders: int | None) -> int:
    """``n_orders`` checked against the stored orders of every item (default: all of them, four)."""
    stored = min(len(it["orders"]) for its in items.values() for it in its.values())
    n = int(n_orders or stored)
    if not 1 <= n <= stored:
        raise ConfigError(f"orders must be between 1 and {stored} (the orders stored per item), got {n}")
    return n


def mc_tasks(tokenizer, papers: list[dict], kind: str, items: dict[str, dict], n_orders: int,
             have: set[tuple]) -> list[dict]:
    """One task per (paper with an item) x order not in ``have``: the prompt in the chat template, the
    order (the stored option shown as A, B, C, D) and the letter of the true list."""
    tasks = []
    for p in papers:
        item = items.get(p["paper_id"])
        if item is None:
            continue
        for k in range(n_orders):
            if (p["paper_id"], kind, k) in have:
                continue
            order = [int(i) for i in item["orders"][k]]
            shown = [shown_names(item["options"][i]) for i in order]
            tasks.append({"paper_id": p["paper_id"], "order_index": k, "order": order,
                          "correct_label": LETTERS4[order.index(int(item["correct_index"]))],
                          "prompt": render_chat(tokenizer, mc_messages(mc4_text(p["title"], p["year"], shown)))})
    return tasks


def ask_mc(model, tokenizer, path: Path, papers: list[dict], kind: str, items: dict[str, dict], n_orders: int,
           batch_size: int, resume: bool = True, letter_mass_min: float | None = None) -> float:
    """The letter probabilities of every (paper, order) of ``kind`` not yet in ``path``, ``batch_size``
    prompts per forward pass, one line per order after each batch. Prints the mean letter mass of the
    kind (a WARNING below ``letter_mass_min``, default base.yaml -> label.letter_mass_min: the model does
    not answer with a letter). Returns that mean."""
    if letter_mass_min is None:
        letter_mass_min = float(load_config()["label"]["letter_mass_min"])
    done = read_jsonl_resume(path) if resume else []
    have = {(r["paper_id"], r["kind"], int(r["order_index"])) for r in done}
    tasks = mc_tasks(tokenizer, papers, kind, items, n_orders, have)
    masses = [float(r["mass"]) for r in done if r["kind"] == kind]
    print(f"[filter] {path.name}: kind {kind}: {len(tasks)} questions to ask ({len(masses)} done)")
    with open(path, "a", encoding="utf-8") as f:
        for b in tqdm(range(0, len(tasks), batch_size), desc=f"multiple choice ({kind})", unit="batch"):
            part = tasks[b:b + batch_size]
            res = letter_probs_batch(model, tokenizer, [t["prompt"] for t in part], LETTERS4, batch_size=batch_size)
            for t, (probs, chosen) in zip(part, res):
                row = {"paper_id": t["paper_id"], "kind": kind, "order_index": t["order_index"], "order": t["order"],
                       "correct_label": t["correct_label"], "probs": probs, "mass": float(sum(probs.values())),
                       "chosen": chosen, "correct": int(chosen == t["correct_label"])}
                masses.append(row["mass"])
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    mean = sum(masses) / len(masses) if masses else float("nan")
    print(f"[filter] kind {kind}: mean probability mass on the four letters = {mean:.3f} over {len(masses)} orders")
    if masses and mean < letter_mass_min:
        print(f"[filter] WARNING: the letter mass is below {letter_mass_min} (label.letter_mass_min): the model does not answer with a letter; "
              "these multiple-choice results should not be trusted (the label stage counts such orders as not correct)")
    return mean


# ── what defines one run's configuration ─────────────────────────────────────

def measure_settings(hf_id: str, limit: int | None, kinds: list[str], n_orders: int, batch_size: int,
                     mc_batch_size: int, noise_rerun: int, noise_batch_size: int, max_new_tokens: int) -> dict:
    """What defines one measure run (two runs with different settings never share a folder)."""
    cfg = load_config()
    papers_file = prepared_dir() / PAPERS_FILE
    return {
        "backend": "local", "model": hf_id, "mode": MEASURE_MODE,
        "decoding": {"method": "greedy", "max_new_tokens": max_new_tokens,
                     "mc_answer": "argmax of the next-token probability of A/B/C/D",
                     "enable_thinking": thinking_of(hf_id), "dtype": cfg["model"].get("dtype")},
        "limit": limit, "kinds": kinds, "n_orders": n_orders, "batch_size": batch_size, "mc_batch_size": mc_batch_size,
        "noise_rerun": noise_rerun, "noise_batch_size": noise_batch_size,
        "papers_sha256": sha256_file(papers_file) if papers_file.exists() else None,
        "items_sha256": {k: sha256_file(KINDS[k][1]()) if KINDS[k][1]().exists() else None for k in kinds},
        "prompts_sha256": {f: sha256_file(prompt_path(f)) for f in PROMPT_FILES},
    }
