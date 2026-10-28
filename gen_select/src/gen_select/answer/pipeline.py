"""Step 1 of gen-select (gen_select/docs/designdoc.md): the open question answered for every paper, one run per
experiment file, of one kind:

- ``kind: sample``: ``n_samples`` sampled answers per paper (``run_sample``; sampling.py);
- ``kind: greedy``: one greedy answer per paper (``run_greedy``; shared_core.llm.generation.generate_batch), the
  baseline, run only when an experiment file asks for it (this round's baseline is the copied Step 1 greedy answers).

``run_answer`` reads the experiment file (``load_experiment``: every key of its kind checked, no default in code) and
runs that kind. Each run opens its folder ``data/runs/answer/<date>_<model>_<tag>/`` through
shared_core.common.runs (settings checked against a folder that already holds a run; a finished run is left as it is),
writes its answers one batch at a time (batches.py: resumable by batch), and completes the run once the file holds
exactly the rows planned: written counts, README, status complete, then the compression of the sampled answers.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from shared_core.authorship.papers import load_papers
from shared_core.authorship.questions.open import PROMPT_FILE
from shared_core.common.config import ConfigError, check_keys, model_spec, path, prompt_path
from shared_core.common.files import compress_jsonl, sha256_file, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)
from shared_core.llm.generation import generate_batch
from shared_core.llm.loading import IDENTITY_KEYS, load_model, model_identity
from shared_core.prompt import open_prompt

from .batches import append_batches, count_rows, plan_batches
from .results import GREEDY, KIND_FILES, SAMPLE, STEP, run_readme
from .sampling import SEED_RULE, batch_seed, check_sampling, generate_sampled, sampling_kwargs

FOLDER = Path(__file__).resolve().parents[3]                 # gen_select/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"
INPUTS = ("inputs",)                                          # under data/: the copied input files (data.md)
# The keys of an experiment file of each kind; each is required (the code holds no second default).
COMMON_KEYS = ("description", "step", "kind", "model", "tag", "papers", "batch_size", "max_new_tokens")
KIND_KEYS = {GREEDY: COMMON_KEYS, SAMPLE: (*COMMON_KEYS, "n_samples", "temperature", "top_p", "top_k", "seed")}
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
    """The settings of an experiment file: ``kind`` greedy or sample, every key of that kind present, none other,
    each value checked."""
    file = experiment_file(name)
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    kind = exp.get("kind")
    if kind not in KIND_KEYS:
        raise ConfigError(f"{file.name}: kind must be one of {sorted(KIND_KEYS)}, got {kind!r}")
    check_keys(exp, KIND_KEYS[kind], file.name)
    missing = [k for k in KIND_KEYS[kind] if k not in exp]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    if exp["step"] != STEP:
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {STEP!r} step")
    bad = [k for k in POSITIVE_INTS if k in exp and (isinstance(exp[k], bool) or not isinstance(exp[k], int) or exp[k] < 1)]
    if bad:
        raise ConfigError(f"{file.name}: {bad} must be integers of at least 1")
    if kind == SAMPLE:
        if isinstance(exp["seed"], bool) or not isinstance(exp["seed"], int):
            raise ConfigError(f"{file.name}: seed must be an integer")
        check_sampling(exp["temperature"], exp["top_p"], exp["top_k"])
    model_spec(exp["model"])                                   # a key of models.yaml, else ConfigError
    return {**exp, "file": file}


def sample_items(papers: list[dict], n_samples: int) -> list[tuple[dict, int]]:
    """Every (paper, sample index) of a sampled run: paper by paper, each paper's indices 0..n_samples-1."""
    return [(p, j) for p in papers for j in range(n_samples)]


# ── a run ────────────────────────────────────────────────────────────────────

def run_answer(exp_name: str | Path, limit: int | None = None, tag: str | None = None,
               accept_code_change: str | None = None, model=None, tokenizer=None) -> Path:
    """The run the experiment file ``exp_name`` asks for (its ``kind``), on every paper (the first ``limit`` papers
    with ``--limit``, tag ``<tag>-smoke<N>``). ``model``/``tokenizer``: an already loaded model (the tests' tiny one);
    else the experiment's model is loaded. Returns the run folder."""
    exp = load_experiment(exp_name)
    return (run_sample if exp["kind"] == SAMPLE else run_greedy)(exp, limit, tag, accept_code_change, model, tokenizer)


def _settings(exp: dict, papers_file: Path, n_papers: int, limit: int | None) -> dict:
    """What run.json records as the run's settings (the model identity is added once the model is loaded)."""
    s = {"kind": exp["kind"], "model": exp["model"], "papers_file": file_entry(papers_file)["file"],
         "papers_sha256": sha256_file(papers_file), "n_papers": n_papers, "limit": limit,
         "prompt_sha256": sha256_file(prompt_path(PROMPT_FILE)), "batch_size": exp["batch_size"],
         "max_new_tokens": exp["max_new_tokens"]}
    if exp["kind"] == SAMPLE:
        s.update({"n_samples": exp["n_samples"], "temperature": exp["temperature"], "top_p": exp["top_p"],
                  "top_k": exp["top_k"], "generate": sampling_kwargs(exp["temperature"], exp["top_p"], exp["top_k"]),
                  "seed": exp["seed"], "seed_rule": SEED_RULE})
    return s


def _open_run(exp: dict, limit, tag, accept_code_change, model, tokenizer, expected_per_paper: int):
    """The papers, the run folder, whether it is already complete (then nothing else is done), and the loaded model,
    with the run card written."""
    papers_file = path("data").joinpath(*INPUTS, exp["papers"])
    papers = load_papers(papers_file)
    if limit is not None:
        default_tag(limit)                                     # refuses a limit below 1
        papers = papers[:limit]
    tag = tag or (exp["tag"] if limit is None else f"{exp['tag']}-{default_tag(limit)}")
    run_dir = new_run_dir(STEP, exp["model"], tag)
    out = run_dir / KIND_FILES[exp["kind"]]
    settings = _settings(exp, papers_file, len(papers), limit)
    if finished_with_settings(run_dir, settings, ignore=IDENTITY_KEYS):
        if exp["kind"] == SAMPLE and out.exists():             # stopped between COMPLETE and the compression
            compress_jsonl(out)
        print(f"[answer] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return papers, run_dir, True, model, tokenizer
    check_settings(run_dir, settings, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings={**(read_run_card(run_dir) or {}).get("settings", {}), **settings},
                   **experiment_entry(exp["file"]), inputs=[file_entry(papers_file)],
                   expected={exp["kind"]: len(papers) * expected_per_paper}, upstream_runs=[])
    if model is None:
        model, tokenizer = load_model(model_spec(exp["model"])["hf_id"])
    identity = model_identity(model, tokenizer)
    stored = (read_run_card(run_dir) or {}).get("settings") or {}
    changed = {k: (stored[k], v) for k, v in identity.items() if k in stored and stored[k] != v}
    if changed:
        raise RunConfigError(f"{run_ref(run_dir)} was written with another model or chat template: {changed}; use a new --tag")
    write_run_card(run_dir, settings={**settings, **identity})
    return papers, run_dir, False, model, tokenizer


def _finish_run(run_dir: Path, kind: str) -> Path:
    """Written counts checked, README, status complete; the sampled answers compressed last (the plain file stays
    until the run is complete)."""
    out = run_dir / KIND_FILES[kind]
    expected = (read_run_card(run_dir) or {})["expected"]
    written = {kind: count_rows(out)}
    if written != expected:
        raise RunConfigError(f"{run_ref(run_dir)}: rows written {written}, expected {expected}: the run is not complete")
    card = write_run_card(run_dir, written=written)
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    if kind == SAMPLE:
        compress_jsonl(out)
    print(f"[answer] {run_ref(run_dir)} complete: {written}")
    return run_dir


def run_sample(exp: dict, limit=None, tag=None, accept_code_change=None, model=None, tokenizer=None) -> Path:
    """``n_samples`` sampled answers per paper, batches of ``batch_size`` rows (paper by paper, each paper's sample
    indices in order), each batch drawn after ``torch.manual_seed(batch_seed(seed, its first row))``."""
    papers, run_dir, done, model, tokenizer = _open_run(exp, limit, tag, accept_code_change, model, tokenizer, exp["n_samples"])
    if done:
        return run_dir
    prompts = {p["paper_id"]: open_prompt(tokenizer, p["title"], p["year"]) for p in papers}

    def sampled(b: int, batch: list[tuple[dict, int]]) -> list[dict]:
        seed = batch_seed(exp["seed"], batch[0][0]["paper_id"], batch[0][1])
        out = generate_sampled(model, tokenizer, [prompts[p["paper_id"]] for p, _ in batch], seed=seed,
                               max_new_tokens=exp["max_new_tokens"], temperature=exp["temperature"], top_p=exp["top_p"],
                               top_k=exp["top_k"])
        return [{"paper_id": p["paper_id"], "sample_index": j, "batch_index": b, "batch_seed": seed, "text": g.text,
                 "finish_reason": g.finish_reason, "n_tokens": g.n_tokens} for (p, j), g in zip(batch, out)]

    append_batches(run_dir / KIND_FILES[SAMPLE], plan_batches(sample_items(papers, exp["n_samples"]), exp["batch_size"]),
                   lambda it: (it[0]["paper_id"], it[1]), sampled, "samples")
    return _finish_run(run_dir, SAMPLE)


def run_greedy(exp: dict, limit=None, tag=None, accept_code_change=None, model=None, tokenizer=None) -> Path:
    """One greedy answer per paper, batches of ``batch_size`` papers in paper order."""
    papers, run_dir, done, model, tokenizer = _open_run(exp, limit, tag, accept_code_change, model, tokenizer, 1)
    if done:
        return run_dir

    def greedy(b: int, batch: list[dict]) -> list[dict]:
        out = generate_batch(model, tokenizer, [open_prompt(tokenizer, p["title"], p["year"]) for p in batch],
                             exp["max_new_tokens"], batch_size=len(batch))
        return [{"paper_id": p["paper_id"], "batch_index": b, "text": g.text, "finish_reason": g.finish_reason,
                 "n_tokens": g.n_tokens} for p, g in zip(batch, out)]

    append_batches(run_dir / KIND_FILES[GREEDY], plan_batches(papers, exp["batch_size"]), lambda p: (p["paper_id"],),
                   greedy, "greedy")
    return _finish_run(run_dir, GREEDY)
