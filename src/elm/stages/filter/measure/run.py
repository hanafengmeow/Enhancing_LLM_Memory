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
first ``mass_check_orders`` orders below base.yaml label.letter_mass_min raises LowLetterMassError. The
options (batch sizes, noise re-run, the letter-mass check, the top tokens per row) default to base.yaml
filter.measure (``option_defaults``) and are all settings of the run. This is the stage's default path
(the old one-question-at-a-time runner is ../old/runner.py, --old-path only); the summary of a measure run
is report.py; the multiple choice (the tasks per order, the asking, the rows, the letter-mass check) is mc.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from tqdm import tqdm

from ....authorship.metrics.panel import panel
from ....authorship.names import cap_words, initial_surname
from ....authorship.papers import load_candidate_papers
from ....authorship.questions import mc4, open as open_question
from ....authorship.questions.open import open_messages
from ....common import runs
from ....common.config import ConfigError, check_keys, load_config, prompt_path
from ....common.files import nan_to_none, read_jsonl, read_jsonl_resume, sha256_file, spaced_indexes
from ....llm.chat import render_chat, thinking_of
from ....llm.generation import generate_batch
from ....llm.loading import model_identity
from ...prepare.results import (load_mc_coauthor, load_mc_team, load_mc_team_b, mc_coauthor_file, mc_team_b_file,
                                mc_team_file, papers_file)
from ..results import MC_FILE, MC_KIND_COAUTHOR, MC_KIND_TEAM, MC_KIND_TEAM_B, MEASURE_MODE, NOISE_FILE, OPEN_FILE, STAGE
from .mc import ask_mc, check_letter_mass, letter_mass_floor, orders_to_ask

PROMPT_FILES = (open_question.PROMPT_FILE, mc4.PROMPT_FILE)   # their sha256 is part of the settings
# The options whose defaults are base.yaml filter.measure (an experiment file's grid and the flags override them;
# the code holds no second default): the batch sizes, the noise re-run, the early letter-mass check (mc.py) and
# the most probable next tokens kept per multiple-choice row.
OPTION_KEYS = ("batch_size", "mc_batch_size", "noise_batch_size", "noise_rerun", "mass_check_orders", "top_tokens")
RESULT_FILES = (OPEN_FILE, MC_FILE, NOISE_FILE)
# The batch sizes change no answer the run keeps (batched = unbatched is tested), so they may change while
# every result file is still empty (a crash before the first row, e.g. out of GPU memory); never afterwards.
BATCH_KEYS = ("batch_size", "mc_batch_size", "noise_batch_size")
IDENTITY_KEYS = ("model_revision", "chat_template_sha256")    # llm/loading.model_identity: known once loaded

# The multiple-choice kinds: the loader and the file of their items in data/prepared/. A kind is asked for the
# papers that have an item (team: every paper; team_b: the second draw's sample; coauthor: the papers that can
# have one, not single-author papers or those without enough co-authors).
KINDS = {MC_KIND_TEAM: (load_mc_team, mc_team_file), MC_KIND_TEAM_B: (load_mc_team_b, mc_team_b_file),
         MC_KIND_COAUTHOR: (load_mc_coauthor, mc_coauthor_file)}


@dataclass
class MeasurePlan:
    """Everything a measure run needs that is known before the model is loaded (``plan_measure``). The
    options have no default here: plan_measure takes them from the call or from base.yaml."""

    out_dir: Path
    hf_id: str
    settings: dict                       # without IDENTITY_KEYS (added by run_measure once the model is loaded)
    batch_size: int
    mc_batch_size: int
    noise_batch_size: int
    noise_rerun: int
    mass_check_orders: int
    top_tokens: int
    max_new_tokens: int
    letter_mass_min: float
    papers: list[dict] = field(default_factory=list)
    items: dict = field(default_factory=dict)
    kinds: list[str] = field(default_factory=list)
    n_orders: int = 0
    resume: bool = True
    expected: dict = field(default_factory=dict)
    card_fields: dict = field(default_factory=dict)
    finished: bool = False               # the folder holds a complete run: nothing to do


def count_option(name: str, value, default: int, minimum: int = 1) -> int:
    """``value`` as an int, ``default`` only when it is None (never for 0); below ``minimum`` is refused."""
    n = default if value is None else int(value)
    if n < minimum:
        raise ConfigError(f"{name} must be at least {minimum}, got {n}")
    return n


def option_defaults() -> dict[str, int]:
    """base.yaml filter.measure: the default of every option of OPTION_KEYS, checked (a key missing there, or
    one that is not an option, e.g. a misspelt one, is refused instead of leaving an option without its value)."""
    section = check_keys(load_config()["filter"].get("measure"), OPTION_KEYS, "base.yaml filter.measure")
    missing = [k for k in OPTION_KEYS if k not in section]
    if missing:
        raise ConfigError(f"base.yaml filter.measure lacks {missing}: every option of the measure path has its default there")
    return section


def written_results(out_dir: Path) -> dict[str, int]:
    """``{file: bytes}`` of the result files of ``out_dir`` that are not empty."""
    return {f: (out_dir / f).stat().st_size for f in RESULT_FILES
            if (out_dir / f).exists() and (out_dir / f).stat().st_size > 0}


def plan_measure(hf_id: str, run_dir: str | Path | None = None, limit: int | None = None, tag: str | None = None,
                 resume: bool = True, kinds: list[str] | None = None, n_orders: int | None = None,
                 batch_size: int | None = None, mc_batch_size: int | None = None, noise_rerun: int | None = None,
                 noise_batch_size: int | None = None, max_new_tokens: int | None = None,
                 card_fields: dict | None = None, letter_mass_min: float | None = None,
                 mass_check_orders: int | None = None, top_tokens: int | None = None) -> MeasurePlan:
    """Every check of a measure run that needs no model, before the model is loaded: the options (None:
    base.yaml filter.measure; a 0 is refused, never read as "default"), the items, the run folder (a
    complete run with the same settings gives ``finished=True`` and nothing else is checked; with other
    settings it is refused),
    ``resume=False`` on a folder that already holds rows (refused: the rows would be written twice), the
    stored settings (the batch sizes may change while no row is written), the code commit, and the letter
    mass of rows already written (a run stopped by LowLetterMassError stops again here, before loading).
    ``letter_mass_min``: default base.yaml label.letter_mass_min (the label stage's threshold, never set apart)."""
    cfg = load_config()
    kinds = [MC_KIND_TEAM] if kinds is None else list(kinds)
    if not kinds:
        raise ConfigError("no multiple-choice kind named: give at least one (team, team_b, coauthor), or leave "
                          "the option out for team")
    unknown = [k for k in kinds if k not in KINDS]
    if unknown:
        raise ConfigError(f"unknown multiple-choice kind(s) {unknown}; choose from {list(KINDS)}")
    if limit is not None and int(limit) < 1:
        raise ConfigError(f"--limit must be at least 1 (got {limit}); leave it out for every paper")
    given, defaults = {"batch_size": batch_size, "mc_batch_size": mc_batch_size, "noise_batch_size": noise_batch_size,
                       "noise_rerun": noise_rerun, "mass_check_orders": mass_check_orders,
                       "top_tokens": top_tokens}, option_defaults()
    plan = MeasurePlan(
        out_dir=Path(), hf_id=hf_id, settings={}, kinds=kinds, resume=resume, card_fields=dict(card_fields or {}),
        **{k: count_option(k, given[k], defaults[k], minimum=0 if k == "noise_rerun" else 1) for k in OPTION_KEYS},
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
    plan.settings = measure_settings(plan, limit)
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
            check_letter_mass(k, [r for r in done if r["kind"] == k], plan.expected["mc"][k], plan.letter_mass_min,
                              plan.mass_check_orders)
    return plan


def run_measure(model, tokenizer, hf_id: str, plan: MeasurePlan | None = None, **options) -> Path:
    """Answer the open question for every candidate paper (``limit``: N evenly spaced), ask each kind's
    multiple choice (for the papers that have an item of that kind) in its first ``n_orders`` stored
    orders (default: all four), then re-answer ``noise_rerun`` evenly spaced papers at
    ``noise_batch_size``. Writes open_results.jsonl, mc_results.jsonl and open_results_noise.jsonl into
    the run folder (``run_dir``, else data/runs/filter/<today>_<model>_<tag>/) and the run card with the
    counts expected; the summary is measure_report.summarize_measure. ``plan`` comes from ``plan_measure``,
    made before loading the model; without it, ``options`` (those of ``plan_measure``) make one. The same
    folder with other settings, other weights or another chat template is refused; so is a complete run
    (FinishedRunError)."""
    plan = plan or plan_measure(hf_id, **options)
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
          f"at batch {plan.noise_batch_size}; letter-mass check: a mean below {plan.letter_mass_min} over a kind's first "
          f"{plan.mass_check_orders} orders stops the run -> {out_dir}")

    answer_open(model, tokenizer, out_dir / OPEN_FILE, plan.papers, plan.batch_size, plan.max_new_tokens, plan.resume)
    for kind in plan.kinds:
        ask_mc(model, tokenizer, out_dir / MC_FILE, plan.papers, kind, plan.items[kind], plan.n_orders,
               plan.mc_batch_size, plan.resume, letter_mass_min=plan.letter_mass_min,
               mass_check_orders=plan.mass_check_orders, top_tokens=plan.top_tokens)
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


# ── what defines one run's configuration ─────────────────────────────────────

def measure_settings(plan: MeasurePlan, limit: int | None) -> dict:
    """What defines one measure run (two runs with different settings never share a folder), from the plan's
    options. The early letter-mass check (``letter_mass_min``, ``mass_check_orders``) is part of it, so a later
    segment of a chain with another threshold is refused like any other setting. Without the model identity
    (IDENTITY_KEYS), which run_measure adds once the model is loaded."""
    cfg = load_config()
    papers = papers_file()
    return {
        "backend": "local", "model": plan.hf_id, "mode": MEASURE_MODE,
        "decoding": {"method": "greedy", "max_new_tokens": plan.max_new_tokens,
                     "mc_answer": "argmax of the next-token probability of A/B/C/D",
                     "enable_thinking": thinking_of(plan.hf_id), "dtype": cfg["model"].get("dtype")},
        "mc_top_tokens": plan.top_tokens,
        "limit": limit, "kinds": plan.kinds, "n_orders": plan.n_orders, "batch_size": plan.batch_size,
        "mc_batch_size": plan.mc_batch_size, "noise_rerun": plan.noise_rerun, "noise_batch_size": plan.noise_batch_size,
        "letter_mass_min": plan.letter_mass_min, "mass_check_orders": plan.mass_check_orders,
        "papers_sha256": sha256_file(papers) if papers.exists() else None,
        "items_sha256": {k: sha256_file(KINDS[k][1]()) if KINDS[k][1]().exists() else None for k in plan.kinds},
        "prompts_sha256": {f: sha256_file(prompt_path(f)) for f in PROMPT_FILES},
    }
