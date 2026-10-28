"""Step 1 of gen-select (gen_select/docs/designdoc.md): for every paper, the open question answered ``n_samples``
times by sampling, and once greedily (the baseline), in one run, in batches of the same ``batch_size``.

``run_sample`` reads the experiment file (``load_experiment``: every key checked, no default in code), opens the run
folder ``data/runs/sample/<date>_<model>_<tag>/`` through shared_core.common.runs (settings checked against a folder
that already holds a run; a finished run is left as it is), writes the greedy pass, then the sampled pass, each as
JSON lines appended one batch at a time, and completes the run once both files hold exactly the rows planned.

Resume (a cluster task stopped at its time limit, the same command again): the batches are planned from the paper
list alone (``plan_batches``), so a resumed run forms the same batches; a batch counts as done only when all of its
rows are in the file, a batch cut off in the middle (a torn last line, or some of its rows) is removed from the file
and drawn again with its own seed (``append_batches``), and rows that do not fit the plan (another paper list, batch
size or sample count) stop the run instead of being mixed in.
"""

from __future__ import annotations

import time
from pathlib import Path

import yaml
from shared_core.authorship.papers import load_papers
from shared_core.common.config import ConfigError, check_keys, model_spec, path, prompt_path
from shared_core.common.files import compress_jsonl, jsonl_line, read_jsonl_resume, sha256_file, temp_file_for, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)
from shared_core.llm.generation import generate_batch
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity
from shared_core.prompt import open_prompt
from shared_core.authorship.questions.open import PROMPT_FILE

from .results import GREEDY_FILE, SAMPLES_FILE, STEP, run_readme
from .sampling import SEED_RULE, batch_seed, check_sampling, generate_sampled, sampling_kwargs

FOLDER = Path(__file__).resolve().parents[3]                 # gen_select/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"
INPUTS = ("inputs",)                                          # under data/: the copied input files (data.md)
# Every key of an experiment file of this step; each is required (the code holds no second default).
EXPERIMENT_KEYS = ("description", "step", "model", "tag", "papers", "n_samples", "temperature", "top_p", "top_k",
                   "seed", "batch_size", "max_new_tokens")
POSITIVE_INTS = ("n_samples", "batch_size", "max_new_tokens")


# ── the experiment file ──────────────────────────────────────────────────────

def experiment_file(name: str | Path) -> Path:
    """An experiment file given as a path (relative to the current folder), or by its name in
    gen_select/config/experiments/; returned absolute, so run.json names exactly the file that was read."""
    p = Path(name)
    if p.is_file():
        return p.resolve()
    q = EXPERIMENTS_DIR / p.name
    if q.is_file():
        return q
    raise ConfigError(f"no experiment file {name} (nor {q})")


def load_experiment(name: str | Path) -> dict:
    """The settings of an experiment file: every key of EXPERIMENT_KEYS present, none other, each value checked."""
    file = experiment_file(name)
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(exp, EXPERIMENT_KEYS, file.name)
    missing = [k for k in EXPERIMENT_KEYS if k not in exp]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    if exp["step"] != STEP:
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {STEP!r} step")
    bad = [k for k in POSITIVE_INTS if isinstance(exp[k], bool) or not isinstance(exp[k], int) or exp[k] < 1]
    if bad or isinstance(exp["seed"], bool) or not isinstance(exp["seed"], int):
        raise ConfigError(f"{file.name}: {bad or ['seed']} must be integers (n_samples, batch_size, max_new_tokens at least 1)")
    check_sampling(exp["temperature"], exp["top_p"], exp["top_k"])
    model_spec(exp["model"])                                   # a key of models.yaml, else ConfigError
    return {**exp, "file": file}


# ── batches ──────────────────────────────────────────────────────────────────

def plan_batches(items: list, batch_size: int) -> list[list]:
    """``items`` in order, cut into batches of ``batch_size`` (the last one shorter)."""
    return [items[b:b + batch_size] for b in range(0, len(items), batch_size)]


def sample_items(papers: list[dict], n_samples: int) -> list[tuple[dict, int]]:
    """Every (paper, sample index) of the sampled pass: paper by paper, each paper's indices 0..n_samples-1."""
    return [(p, j) for p in papers for j in range(n_samples)]


def append_batches(file: Path, batches: list[list], key_of, answer, label: str) -> int:
    """Append the rows of every batch not yet complete in ``file``; returns how many batches were answered now.

    ``key_of(item)`` is the key a row carries for an item (with its ``batch_index``); ``answer(index, batch)`` returns
    the rows of one batch, in the order of its items. A batch is complete when the file holds exactly its keys; a
    batch holding only some of them (a process stopped while writing it) is removed, through a temporary file and a
    rename, and answered again. A row whose batch or key is not in the plan stops the run (RunConfigError)."""
    planned = [[key_of(it) for it in batch] for batch in batches]
    rows = read_jsonl_resume(file)                        # a torn last line is cut off the file
    held: dict[int, list] = {}
    for r in rows:
        b = r.get("batch_index")
        key = key_of_row(r)
        if not isinstance(b, int) or not 0 <= b < len(planned) or key not in planned[b]:
            raise RunConfigError(f"{file}: a row ({key}, batch {b}) is not in this run's plan: the file was written with "
                                 "another paper list, batch size or sample count")
        held.setdefault(b, []).append(key)
    complete = {b for b, keys in held.items() if sorted(keys) == sorted(planned[b])}
    partial = set(held) - complete
    if partial:
        tmp = temp_file_for(file)
        tmp.write_text("".join(jsonl_line(r) for r in rows if r["batch_index"] in complete), encoding="utf-8")
        tmp.replace(file)
        print(f"[{label}] batches {sorted(partial)} were written only in part: removed, drawn again")
    todo = [b for b in range(len(batches)) if b not in complete]
    print(f"[{label}] {len(todo)} of {len(batches)} batches to answer")
    if not todo:
        return 0                                          # never open (and so never create) the file with nothing to add
    start = time.time()
    with open(file, "a", encoding="utf-8") as f:
        for n, b in enumerate(todo, 1):
            out = answer(b, batches[b])
            f.write("".join(jsonl_line(r) for r in out))
            f.flush()
            if n % 10 == 0 or n == len(todo):
                print(f"[{label}] {n}/{len(todo)} batches, {(time.time() - start) / n:.1f} s a batch")
    return len(todo)


def key_of_row(row: dict) -> tuple:
    """The key of a written row: (paper id,) for a greedy row, (paper id, sample index) for a sampled one."""
    return (row["paper_id"],) if "sample_index" not in row else (row["paper_id"], row["sample_index"])


def count_rows(file: Path) -> int:
    return sum(1 for _ in read_jsonl_resume(file)) if file.exists() else 0


# ── the run ──────────────────────────────────────────────────────────────────

def run_settings(exp: dict, papers_file: Path, n_papers: int, limit: int | None) -> dict:
    """What run.json records as the run's settings (the model identity is added once the model is loaded)."""
    return {"model": exp["model"], "papers_file": file_entry(papers_file)["file"], "papers_sha256": sha256_file(papers_file),
            "n_papers": n_papers, "limit": limit, "prompt_sha256": sha256_file(prompt_path(PROMPT_FILE)),
            "n_samples": exp["n_samples"], "temperature": exp["temperature"], "top_p": exp["top_p"], "top_k": exp["top_k"],
            "generate": sampling_kwargs(exp["temperature"], exp["top_p"], exp["top_k"]), "seed": exp["seed"],
            "seed_rule": SEED_RULE, "batch_size": exp["batch_size"], "max_new_tokens": exp["max_new_tokens"]}


def run_sample(exp_name: str | Path, limit: int | None = None, tag: str | None = None,
               accept_code_change: str | None = None, model=None, tokenizer=None) -> Path:
    """Step 1 for the experiment file ``exp_name``: the greedy and the sampled answers of every paper (the first
    ``limit`` papers with ``--limit``, tag ``<tag>-smoke<N>``). ``model``/``tokenizer``: an already loaded model (the
    tests' tiny one); else the experiment's model is loaded. Returns the run folder."""
    exp = load_experiment(exp_name)
    papers_file = path("data").joinpath(*INPUTS, exp["papers"])
    papers = load_papers(papers_file)
    if limit is not None:
        default_tag(limit)                                     # refuses a limit below 1
        papers = papers[:limit]
    tag = tag or (exp["tag"] if limit is None else f"{exp['tag']}-{default_tag(limit)}")
    run_dir = new_run_dir(STEP, exp["model"], tag)
    settings = run_settings(exp, papers_file, len(papers), limit)
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        if (run_dir / SAMPLES_FILE).exists():                  # stopped between COMPLETE and the compression
            compress_jsonl(run_dir / SAMPLES_FILE)
        print(f"[sample] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)
    expected = {"greedy": len(papers), "samples": len(papers) * exp["n_samples"]}
    write_run_card(run_dir, status=STARTED, settings={**(read_run_card(run_dir) or {}).get("settings", {}), **settings},
                   **experiment_entry(exp["file"]), inputs=[file_entry(papers_file)], expected=expected, upstream_runs=[])

    if model is None:
        model, tokenizer = load_model(model_spec(exp["model"])["hf_id"])
    identity = model_identity(model, tokenizer)
    stored = (read_run_card(run_dir) or {}).get("settings") or {}
    changed = {k: (stored[k], v) for k, v in identity.items() if k in stored and stored[k] != v}
    if changed:
        raise RunConfigError(f"{run_ref(run_dir)} was written with another model or chat template: {changed}; use a new --tag")
    write_run_card(run_dir, settings={**settings, **identity})

    prompts = {p["paper_id"]: open_prompt(tokenizer, p["title"], p["year"]) for p in papers}
    bs, max_new = exp["batch_size"], exp["max_new_tokens"]

    def greedy(b: int, batch: list[dict]) -> list[dict]:
        out = generate_batch(model, tokenizer, [prompts[p["paper_id"]] for p in batch], max_new, batch_size=len(batch))
        return [{"paper_id": p["paper_id"], "batch_index": b, "text": g.text, "finish_reason": g.finish_reason,
                 "n_tokens": g.n_tokens} for p, g in zip(batch, out)]

    def sampled(b: int, batch: list[tuple[dict, int]]) -> list[dict]:
        seed = batch_seed(exp["seed"], batch[0][0]["paper_id"], batch[0][1])
        out = generate_sampled(model, tokenizer, [prompts[p["paper_id"]] for p, _ in batch], seed=seed,
                               max_new_tokens=max_new, temperature=exp["temperature"], top_p=exp["top_p"], top_k=exp["top_k"])
        return [{"paper_id": p["paper_id"], "sample_index": j, "batch_index": b, "batch_seed": seed, "text": g.text,
                 "finish_reason": g.finish_reason, "n_tokens": g.n_tokens} for (p, j), g in zip(batch, out)]

    append_batches(run_dir / GREEDY_FILE, plan_batches(papers, bs), lambda p: (p["paper_id"],), greedy, "greedy")
    append_batches(run_dir / SAMPLES_FILE, plan_batches(sample_items(papers, exp["n_samples"]), bs),
                   lambda it: (it[0]["paper_id"], it[1]), sampled, "samples")

    written = {"greedy": count_rows(run_dir / GREEDY_FILE), "samples": count_rows(run_dir / SAMPLES_FILE)}
    if written != expected:
        raise RunConfigError(f"{run_ref(run_dir)}: rows written {written}, expected {expected}: the run is not complete")
    card = write_run_card(run_dir, written=written)
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    compress_jsonl(run_dir / SAMPLES_FILE)                  # last: the plain file stays until the run is complete
    print(f"[sample] {run_ref(run_dir)} complete: {written}")
    return run_dir
