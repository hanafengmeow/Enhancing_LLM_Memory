"""Asking the questions of the measure path (plan v3 step 1; GPU): the open question for every paper
in left-padded batches, scored with the metric panel; the "team" multiple choice in its stored orders
(the true list once in each position), the letter probabilities read in one forward pass per order,
and, with kind "team_b", the second draw of the false lists for the sampled papers that have an item
(the same orders, rows marked by their kind; kind "coauthor" likewise); and an optional noise re-run of
some papers at another batch size (the batch that an answer came from is the only thing that changes, so
a changed text is batching noise). One JSON line per answer, appended as soon as its batch is done; a
stopped run continues where it was, per kind (a torn last line is dropped and redone).

``plan_measure`` does every check that needs no model (settings, finished run, ``--no-resume`` on a
folder with rows, the letter mass of rows already written), so a wrong config fails before the 2-11
minutes of loading; ``run_measure`` adds the model identity (weights revision, chat-template hash) to the
settings and asks. A low letter mass stops the run (plan_v3_code.md section 5): the mean of each kind's
first MASS_CHECK_ORDERS orders below base.yaml label.letter_mass_min raises LowLetterMassError. The old
one-question-at-a-time runner stays in ../runner.py; the summary of a measure run is report.py next to
this file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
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
from ....llm.loading import model_identity
from ....llm.scoring import letter_readout_batch
from ...prepare.results import (load_mc_coauthor, load_mc_team, load_mc_team_b, mc_coauthor_file, mc_team_b_file,
                                mc_team_file)
from ..results import MC_FILE, MC_KIND_COAUTHOR, MC_KIND_TEAM, MC_KIND_TEAM_B, MEASURE_MODE, NOISE_FILE, OPEN_FILE, STAGE

PROMPT_FILES = (open_question.PROMPT_FILE, mc4.PROMPT_FILE)   # their sha256 is part of the settings
DEFAULT_BATCH_SIZE, DEFAULT_MC_BATCH_SIZE, DEFAULT_NOISE_BATCH_SIZE = 8, 32, 1   # the experiment file sets them
RESULT_FILES = (OPEN_FILE, MC_FILE, NOISE_FILE)
# The batch sizes change no answer the run keeps (batched = unbatched is tested), so they may change while
# every result file is still empty (a crash before the first row, e.g. out of GPU memory); never afterwards.
BATCH_KEYS = ("batch_size", "mc_batch_size", "noise_batch_size")
IDENTITY_KEYS = ("model_revision", "chat_template_sha256")    # llm/loading.model_identity: known once loaded
# The early letter-mass check: the mean mass of a kind's first 256 orders (all of them when the kind has
# fewer) below base.yaml label.letter_mass_min stops the run. 256 orders = 8 batches of 32, about a minute
# on an H200: enough for a stable mean, early enough that a template or prompt fault costs little GPU time.
MASS_CHECK_ORDERS = 256
TOP_TOKENS = 5   # per multiple-choice row: the 5 most probable next tokens (why the mass is low, if it is)

# The multiple-choice kinds: the loader and the file of their items in data/prepared/. A kind is asked for the
# papers that have an item (team: every paper; team_b: the second draw's sample; coauthor: the papers that can
# have one, not single-author papers or those without enough co-authors).
KINDS = {MC_KIND_TEAM: (load_mc_team, mc_team_file), MC_KIND_TEAM_B: (load_mc_team_b, mc_team_b_file),
         MC_KIND_COAUTHOR: (load_mc_coauthor, mc_coauthor_file)}


class LowLetterMassError(RuntimeError):
    """The mean letter mass of a kind's first orders is below label.letter_mass_min: the model does not
    answer with a letter, so its multiple-choice rows would mean nothing. The run stops."""


@dataclass
class MeasurePlan:
    """Everything a measure run needs that is known before the model is loaded (``plan_measure``)."""

    out_dir: Path
    hf_id: str
    settings: dict                       # without IDENTITY_KEYS (added by run_measure once the model is loaded)
    papers: list[dict] = field(default_factory=list)
    items: dict = field(default_factory=dict)
    kinds: list[str] = field(default_factory=list)
    n_orders: int = 0
    batch_size: int = DEFAULT_BATCH_SIZE
    mc_batch_size: int = DEFAULT_MC_BATCH_SIZE
    noise_rerun: int = 0
    noise_batch_size: int = DEFAULT_NOISE_BATCH_SIZE
    max_new_tokens: int = 0
    resume: bool = True
    expected: dict = field(default_factory=dict)
    card_fields: dict = field(default_factory=dict)
    letter_mass_min: float = 0.0
    finished: bool = False               # the folder holds a complete run: nothing to do


def letter_mass_floor() -> float:
    """base.yaml label.letter_mass_min: the one definition of "the model answers with a letter" (the label
    stage counts an order below it as not correct; here a kind whose first orders average below it stops)."""
    return float(load_config()["label"]["letter_mass_min"])


def count_option(name: str, value, default: int, minimum: int = 1) -> int:
    """``value`` as an int, ``default`` only when it is None (never for 0); below ``minimum`` is refused."""
    n = default if value is None else int(value)
    if n < minimum:
        raise ConfigError(f"{name} must be at least {minimum}, got {n}")
    return n


def written_results(out_dir: Path) -> dict[str, int]:
    """``{file: bytes}`` of the result files of ``out_dir`` that are not empty."""
    return {f: (out_dir / f).stat().st_size for f in RESULT_FILES
            if (out_dir / f).exists() and (out_dir / f).stat().st_size > 0}


def plan_measure(hf_id: str, run_dir: str | Path | None = None, limit: int | None = None, tag: str | None = None,
                 resume: bool = True, kinds=(MC_KIND_TEAM,), n_orders: int | None = None,
                 batch_size: int | None = None, mc_batch_size: int | None = None, noise_rerun: int | None = 0,
                 noise_batch_size: int | None = None, max_new_tokens: int | None = None,
                 card_fields: dict | None = None, letter_mass_min: float | None = None) -> MeasurePlan:
    """Every check of a measure run that needs no model, before the model is loaded: the options (a 0 is
    refused, never read as "default"), the items, the run folder (a complete run with the same settings
    gives ``finished=True`` and nothing else is checked; with other settings it is refused),
    ``resume=False`` on a folder that already holds rows (refused: the rows would be written twice), the
    stored settings (the batch sizes may change while no row is written), the code commit, and the letter
    mass of rows already written (a run stopped by LowLetterMassError stops again here, before loading).
    ``letter_mass_min``: default base.yaml label.letter_mass_min."""
    cfg = load_config()
    kinds = list(kinds or [MC_KIND_TEAM])
    unknown = [k for k in kinds if k not in KINDS]
    if unknown:
        raise ConfigError(f"unknown multiple-choice kind(s) {unknown}; choose from {list(KINDS)}")
    if limit is not None and int(limit) < 1:
        raise ConfigError(f"--limit must be at least 1 (got {limit}); leave it out for every paper")
    plan = MeasurePlan(
        out_dir=Path(), hf_id=hf_id, settings={}, kinds=kinds, resume=resume, card_fields=dict(card_fields or {}),
        batch_size=count_option("batch_size", batch_size, DEFAULT_BATCH_SIZE),
        mc_batch_size=count_option("mc_batch_size", mc_batch_size, DEFAULT_MC_BATCH_SIZE),
        noise_batch_size=count_option("noise_batch_size", noise_batch_size, DEFAULT_NOISE_BATCH_SIZE),
        noise_rerun=count_option("noise_rerun", noise_rerun, 0, minimum=0),
        max_new_tokens=count_option("max_new_tokens", max_new_tokens, int(cfg["model"]["max_new_tokens"])),
        letter_mass_min=letter_mass_floor() if letter_mass_min is None else float(letter_mass_min))

    plan.papers = load_candidate_papers(limit)
    plan.items = {k: KINDS[k][0]() for k in kinds}
    missing = [k for k, its in plan.items.items() if not its]
    if missing:
        raise ConfigError(f"no items for kind(s) {missing}: build them first (scripts/prepare/build_team_items.py; "
                          "coauthor: scripts/prepare/build_coauthor_items.py)")
    plan.n_orders = orders_to_ask(plan.items, n_orders)

    plan.out_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, hf_id, tag or runs.default_tag(limit))
    plan.out_dir.mkdir(parents=True, exist_ok=True)
    plan.settings = measure_settings(hf_id, limit, kinds, plan.n_orders, plan.batch_size, plan.mc_batch_size,
                                     plan.noise_rerun, plan.noise_batch_size, plan.max_new_tokens)
    if runs.is_finished(plan.out_dir):           # the same run again (a chain's next task): nothing to do
        diff = runs.settings_diff((runs.read_run_card(plan.out_dir) or {}).get("settings") or {}, plan.settings,
                                  IDENTITY_KEYS)
        if diff:
            raise runs.RunConfigError(f"{runs.run_ref(plan.out_dir)} is a complete run with other settings "
                                      f"({', '.join(diff)}): a finished run is never rewritten; use a new --tag.")
        plan.finished = True
        return plan
    written = written_results(plan.out_dir)
    if written and not resume:
        raise runs.RunConfigError(
            f"--no-resume needs a run folder without result rows, but {plan.out_dir} holds "
            f"{', '.join(f'{f} ({n} bytes)' for f, n in written.items())}: the rows would be written twice. "
            "Continue the run without --no-resume, or use a new --tag.")
    runs.check_settings(plan.out_dir, plan.settings, ignore=IDENTITY_KEYS + (() if written else BATCH_KEYS))
    papers_ids = {p["paper_id"] for p in plan.papers}
    plan.expected = {"open": len(plan.papers), "noise": min(plan.noise_rerun, len(plan.papers)),
                     "mc": {k: plan.n_orders * sum(pid in its for pid in papers_ids) for k, its in plan.items.items()}}
    if resume and (plan.out_dir / MC_FILE).exists():
        done = read_jsonl_resume(plan.out_dir / MC_FILE)
        for k in kinds:
            check_letter_mass(k, [r for r in done if r["kind"] == k], plan.expected["mc"][k], plan.letter_mass_min)
    return plan


def run_measure(model, tokenizer, hf_id: str, run_dir: str | Path | None = None, limit: int | None = None,
                tag: str | None = None, resume: bool = True, kinds=(MC_KIND_TEAM,), n_orders: int | None = None,
                batch_size: int | None = None, mc_batch_size: int | None = None, noise_rerun: int | None = 0,
                noise_batch_size: int | None = None, max_new_tokens: int | None = None,
                card_fields: dict | None = None, letter_mass_min: float | None = None,
                plan: MeasurePlan | None = None) -> Path:
    """Answer the open question for every candidate paper (``limit``: N evenly spaced), ask each kind's
    multiple choice (for the papers that have an item of that kind) in its first ``n_orders`` stored
    orders (default: all four), then re-answer ``noise_rerun`` evenly spaced papers at
    ``noise_batch_size``. Writes open_results.jsonl, mc_results.jsonl and open_results_noise.jsonl into
    the run folder (``run_dir``, else data/runs/filter/<today>_<model>_<tag>/) and the run card with the
    counts expected; the summary is measure_report.summarize_measure. ``plan`` (from ``plan_measure``,
    made before loading the model) replaces the other options. The same folder with other settings, other
    weights or another chat template is refused; so is a complete run (FinishedRunError)."""
    plan = plan or plan_measure(hf_id, run_dir, limit, tag, resume, kinds, n_orders, batch_size, mc_batch_size,
                                noise_rerun, noise_batch_size, max_new_tokens, card_fields, letter_mass_min)
    out_dir = plan.out_dir
    if plan.finished:
        raise runs.FinishedRunError(f"{runs.run_ref(out_dir)} is complete: a finished run is never rewritten (data.md)")
    settings = {**plan.settings, **model_identity(model, tokenizer)}
    runs.check_settings(out_dir, settings, ignore=() if written_results(out_dir) else BATCH_KEYS)
    fields = {**plan.card_fields, "expected": plan.expected}
    if runs.read_run_card(out_dir):
        runs.write_run_card(out_dir, settings=settings, **fields)
    else:
        runs.write_run_card(out_dir, date=runs.today(), step=STAGE, backend="local", model=hf_id, settings=settings,
                            status="started", **fields)
    print(f"[filter] measure: {len(plan.papers)} papers; kinds {plan.kinds} x {plan.n_orders} orders; open batch "
          f"{plan.batch_size}, multiple-choice batch {plan.mc_batch_size}; noise re-run {plan.expected['noise']} papers "
          f"at batch {plan.noise_batch_size} -> {out_dir}")

    answer_open(model, tokenizer, out_dir / OPEN_FILE, plan.papers, plan.batch_size, plan.max_new_tokens, plan.resume)
    for kind in plan.kinds:
        ask_mc(model, tokenizer, out_dir / MC_FILE, plan.papers, kind, plan.items[kind], plan.n_orders,
               plan.mc_batch_size, plan.resume, letter_mass_min=plan.letter_mass_min)
    if plan.expected["noise"]:
        rerun_open(model, tokenizer, out_dir, plan.papers, plan.noise_rerun, plan.noise_batch_size,
                   plan.max_new_tokens, plan.resume)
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
    n = stored if n_orders is None else int(n_orders)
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
    prompts per forward pass, one line per order after each batch (``mc_row``). Once the kind's first
    MASS_CHECK_ORDERS orders are written (all of them for a smaller kind), their mean letter mass is
    checked (``check_letter_mass``: below ``letter_mass_min``, default base.yaml label.letter_mass_min,
    the run stops). At the end the mean mass of the kind is printed, a WARNING below the threshold.
    Returns that mean."""
    if letter_mass_min is None:
        letter_mass_min = letter_mass_floor()
    done = read_jsonl_resume(path) if resume else []
    have = {(r["paper_id"], r["kind"], int(r["order_index"])) for r in done}
    tasks = mc_tasks(tokenizer, papers, kind, items, n_orders, have)
    rows = [r for r in done if r["kind"] == kind]
    n_total = len(rows) + len(tasks)
    print(f"[filter] {path.name}: kind {kind}: {len(tasks)} questions to ask ({len(rows)} done)")
    checked = check_letter_mass(kind, rows, n_total, letter_mass_min)
    with open(path, "a", encoding="utf-8") as f:
        for b in tqdm(range(0, len(tasks), batch_size), desc=f"multiple choice ({kind})", unit="batch"):
            part = tasks[b:b + batch_size]
            res = letter_readout_batch(model, tokenizer, [t["prompt"] for t in part], LETTERS4, batch_size=batch_size,
                                       top_k=TOP_TOKENS)
            for t, r in zip(part, res):
                row = mc_row(kind, t, r)
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if not checked:
                checked = check_letter_mass(kind, rows, n_total, letter_mass_min)
    masses = [float(r["mass"]) for r in rows]
    mean = sum(masses) / len(masses) if masses else float("nan")
    print(f"[filter] kind {kind}: mean probability mass on the four letters = {mean:.3f} over {len(masses)} orders")
    if masses and mean < letter_mass_min:
        print(f"[filter] WARNING: the letter mass is below {letter_mass_min} (label.letter_mass_min): the model does not answer with a letter; "
              "these multiple-choice results should not be trusted (the label stage counts such orders as not correct)")
    return mean


def mc_row(kind: str, task: dict, r) -> dict:
    """One line of mc_results.jsonl (MEASURE_MC_KEYS) from a task of ``mc_tasks`` and its
    ``llm.scoring.LetterReadout`` (non-finite probabilities never get here: the readout raises)."""
    return {"paper_id": task["paper_id"], "kind": kind, "order_index": task["order_index"], "order": task["order"],
            "correct_label": task["correct_label"], "probs": r.probs, "mass": r.mass, "chosen": r.chosen,
            "correct": int(r.chosen == task["correct_label"]), "letter_token_probs": r.token_probs,
            "top_tokens": r.top_tokens}


def check_letter_mass(kind: str, rows: list[dict], n_total: int, letter_mass_min: float) -> bool:
    """The early check of the letter mass: once ``rows`` (of one kind, in file order) hold the first
    ``min(MASS_CHECK_ORDERS, n_total)`` orders of the kind, their mean mass below ``letter_mass_min``
    raises LowLetterMassError, naming the next tokens the model prefers (``top_tokens``). Returns True
    when the check was made (passed), False while too few rows are written."""
    n_check = min(MASS_CHECK_ORDERS, n_total)
    if n_check == 0 or len(rows) < n_check:
        return False
    first = rows[:n_check]
    mean = sum(float(r["mass"]) for r in first) / n_check
    if mean < letter_mass_min:
        favourite: dict[str, int] = {}
        for r in first:
            if r.get("top_tokens"):
                tok = r["top_tokens"][0][1]
                favourite[tok] = favourite.get(tok, 0) + 1
        common = ", ".join(f"{t!r} x{n}" for t, n in sorted(favourite.items(), key=lambda x: -x[1])[:3])
        raise LowLetterMassError(
            f"kind {kind}: the mean letter mass of the first {n_check} orders is {mean:.3f}, below "
            f"label.letter_mass_min = {letter_mass_min} (base.yaml): the model does not answer with a letter, so its "
            f"multiple-choice rows would mean nothing. The run stops (plan_v3_code.md section 5)."
            + (f" Most probable next token instead: {common}." if common else "")
            + f" The rows written so far stay in {MC_FILE} (letter_token_probs, top_tokens); check the prompt and "
              "the chat template before a new run (a new --tag).")
    return True


# ── what defines one run's configuration ─────────────────────────────────────

def measure_settings(hf_id: str, limit: int | None, kinds: list[str], n_orders: int, batch_size: int,
                     mc_batch_size: int, noise_rerun: int, noise_batch_size: int, max_new_tokens: int) -> dict:
    """What defines one measure run (two runs with different settings never share a folder). Without the
    model identity (IDENTITY_KEYS), which run_measure adds once the model is loaded."""
    cfg = load_config()
    papers_file = prepared_dir() / PAPERS_FILE
    return {
        "backend": "local", "model": hf_id, "mode": MEASURE_MODE,
        "decoding": {"method": "greedy", "max_new_tokens": max_new_tokens,
                     "mc_answer": "argmax of the next-token probability of A/B/C/D",
                     "enable_thinking": thinking_of(hf_id), "dtype": cfg["model"].get("dtype")},
        "mc_top_tokens": TOP_TOKENS,
        "limit": limit, "kinds": kinds, "n_orders": n_orders, "batch_size": batch_size, "mc_batch_size": mc_batch_size,
        "noise_rerun": noise_rerun, "noise_batch_size": noise_batch_size,
        "papers_sha256": sha256_file(papers_file) if papers_file.exists() else None,
        "items_sha256": {k: sha256_file(KINDS[k][1]()) if KINDS[k][1]().exists() else None for k in kinds},
        "prompts_sha256": {f: sha256_file(prompt_path(f)) for f in PROMPT_FILES},
    }
