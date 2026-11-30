"""The judge step (starts_choice/docs/designdoc.md, step 2), ``run_judge``: every candidate of the complete answer runs
named by the experiment file is read by a hosted model through OpenRouter (client.py) and labelled (results.LABELS):
one call a paper, its whole pool in the pool's order, the answer bound to a JSON schema. The judge is sent the
candidates' texts only: no title, no true authors. Nothing is scored here.

A call's answer is accepted when it parses, codes every candidate once by its number with a known letter, and gives
the names of every candidate coded names_plus_text; else the call is made again, up to ``max_attempts`` times, and then the
run stops (JudgeAnswerError): a paper is never written with a guessed label. The papers are asked in batches of
``batch_size`` (``workers`` calls at once) and a stopped run resumes at the first batch not complete
(shared_core.common.answer_runs.batches). Every call costs money: the run is made only when the user asked for it
(experiments.md).

Refused: an experiment file with a key missing or unknown or a value out of range; answer runs that do not fit
(answer.results.load_shards); a run folder holding other settings.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from shared_core.common.answer_runs.batches import append_batches, count_rows, plan_batches
from shared_core.common.config import ConfigError, check_keys, model_spec, path
from shared_core.common.files import compress_jsonl, iter_jsonl_resume, sha256_file, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)

from ..answer.results import load_inputs, load_shards
from . import client
from .results import BROKEN, NAMES, NAMES_PLUS_TEXT, NO_NAMES, STEP, VERDICT_COLUMNS, VERDICTS_FILE, run_readme

FOLDER = Path(__file__).resolve().parents[3]                 # starts_choice/
EXPERIMENTS_DIR, PROMPTS_DIR = FOLDER / "config" / "experiments", FOLDER / "config" / "prompts"
COUNTS = ("shards", "max_tokens", "max_attempts", "batch_size", "workers")
EFFORTS = ("low", "medium", "high")
KEYS = ("description", "step", "tag", "model", "answer_tag", "papers", "judge_model", "prompt", "reasoning_effort", *COUNTS)
CODES = {"N": NAMES, "T": NAMES_PLUS_TEXT, "X": NO_NAMES, "B": BROKEN}       # the one-letter code of each label in a judge's answer
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["codes", "names"], "properties": {
    "codes": {"type": "string"},
    "names": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["n", "names"],
                                         "properties": {"n": {"type": "integer"}, "names": {"type": "array", "items": {"type": "string"}}}}}}}


class JudgeAnswerError(RuntimeError):
    """A paper whose answers did not pass the checks after every attempt."""


def load_experiment(name: str | Path) -> dict:
    """Every key of KEYS present and none other (no default in code), each checked; returns them with ``file``."""
    p = Path(name)
    file = p.resolve() if p.is_file() else EXPERIMENTS_DIR / p
    if not file.is_file():
        raise ConfigError(f"no experiment file {name} (nor {file})")
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(exp, KEYS, file.name)
    missing = [k for k in KEYS if k not in exp]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    if exp["step"] != STEP:
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {STEP!r} step")
    for k in COUNTS:
        if not isinstance(exp[k], int) or isinstance(exp[k], bool) or exp[k] < 1:
            raise ConfigError(f"{file.name}: {k} must be a whole number, at least 1")
    if exp["reasoning_effort"] not in EFFORTS:
        raise ConfigError(f"{file.name}: reasoning_effort is one of {EFFORTS}")
    files = exp["papers"]
    if not (isinstance(files, list) and files and all(isinstance(f, str) and f.strip() for f in files) and len(set(files)) == len(files)):
        raise ConfigError(f"{file.name}: papers must be a list of different file names of data/inputs/")
    for k in ("description", "tag", "answer_tag", "judge_model", "prompt"):
        if not isinstance(exp[k], str) or not exp[k].strip():
            raise ConfigError(f"{file.name}: {k} must be non-empty text")
    if not (PROMPTS_DIR / exp["prompt"]).is_file():
        raise ConfigError(f"{file.name}: no prompt file {PROMPTS_DIR / exp['prompt']}")
    model_spec(exp["model"])                                   # the answer runs' model, a key of models.yaml
    return {**exp, "file": file}


def prompt_text(template: str, texts: list[str]) -> str:
    """The judge's prompt for one paper's candidates: each as a JSON object ``{"n": place, "text": ...}`` on its own
    line, so no candidate's own quotes, line breaks or numbers can be read as the frame."""
    lines = "\n".join(json.dumps({"n": i, "text": t}, ensure_ascii=False) for i, t in enumerate(texts))
    return template.format(n=len(texts), candidates=lines)


def parse_answer(text: str, n: int) -> tuple[list[str], list]:
    """``(labels, names)`` of a judge's answer for ``n`` candidates, each in the candidates' order. The answer is a JSON
    object ``{"codes": "0N 1T 2X ...", "names": [{"n": 1, "names": [...]}]}``: one item per candidate, its number and
    the letter of its label (CODES), so every candidate is answered by its number at a quarter of the tokens of one
    JSON object each; and the names of each candidate coded T. ValueError when the text is no such JSON, the items are
    not exactly the numbers 0 .. n-1 in order each with a letter of CODES, or a candidate coded T has no names (no
    entry, an empty list, an empty string). Names given for a candidate of another code are not kept (``names`` is
    None there; the raw answer holds them)."""
    try:
        answer = json.loads(text)
        codes, given = answer["codes"], answer["names"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise ValueError(f"no JSON object with codes and names: {e!r}") from None
    if not isinstance(codes, str) or not isinstance(given, list):
        raise ValueError("codes is not a string or names is not a list")
    items = codes.split()
    if len(items) != n or any(it[:-1] != str(i) or it[-1:] not in CODES for i, it in enumerate(items)):
        raise ValueError(f"{len(items)} items, not the numbers 0 to {n - 1} in order, each with one of {'/'.join(CODES)}: {codes[:120]!r}")
    labels = [CODES[it[-1]] for it in items]
    by_n = {e.get("n"): e.get("names") for e in given if isinstance(e, dict)}
    names = []
    for i, label in enumerate(labels):
        got = by_n.get(i)
        if label == NAMES_PLUS_TEXT and not (isinstance(got, list) and got and all(isinstance(x, str) and x.strip() for x in got)):
            raise ValueError(f"candidate {i}: coded T without its names ({got!r})")
        names.append(got if label == NAMES_PLUS_TEXT else None)
    return labels, names


def judged_row(exp: dict, template: str, pid: str, pool: str, texts: list[str], batch_index: int) -> dict:
    """One paper's row (results.VERDICT_COLUMNS): the first answer that passes ``parse_answer``, of at most
    ``max_attempts`` calls; JudgeAnswerError when none does."""
    body = client.request_body(exp["judge_model"], prompt_text(template, texts), SCHEMA, exp["max_tokens"], exp["reasoning_effort"])
    why = "no attempt"
    for attempt in range(1, exp["max_attempts"] + 1):
        got = client.chat(body)
        try:
            labels, names = parse_answer(got["text"], len(texts))
        except ValueError as e:
            why = f"{e} (finish_reason {got['finish_reason']})"
            continue
        return {"paper_id": pid, "batch_index": batch_index, "pool": pool, "n_candidates": len(texts), "labels": labels,
                "names": names, "raw": got["text"], "judge_model": got["model"], "response_id": got["id"],
                "finish_reason": got["finish_reason"], "usage": got["usage"], "attempts": attempt}
    raise JudgeAnswerError(f"paper {pid}: no usable answer in {exp['max_attempts']} calls; the last: {why}")


def run_judge(exp_name: str | Path, limit: int | None = None, tag: str | None = None) -> Path:
    """The judge run of an experiment file; ``limit``: only the first N papers of the inputs, into the run
    ``<tag>-smokeN``. The same command continues a stopped run and does nothing on a complete one. Returns its folder."""
    exp = load_experiment(exp_name)
    papers_files = [path("data") / "inputs" / f for f in exp["papers"]]
    ids = [p["paper_id"] for p in load_inputs(papers_files)]
    shards = load_shards(exp["answer_tag"], exp["shards"], exp["model"], ids)
    pool = shards["settings"]["pool"]
    suffix = "" if limit is None else f"-{default_tag(limit)}"
    ids = ids if limit is None else ids[:limit]
    template_file = PROMPTS_DIR / exp["prompt"]
    settings = {"answer_tag": exp["answer_tag"], "shards": exp["shards"], "answer_runs": shards["runs"], "model": exp["model"],
                "pool": pool, "judge_model": exp["judge_model"], "prompt": exp["prompt"], "prompt_sha256": sha256_file(template_file),
                "reasoning_effort": exp["reasoning_effort"], "max_tokens": exp["max_tokens"], "max_attempts": exp["max_attempts"],
                "batch_size": exp["batch_size"], "limit": limit, "n_papers": len(ids)}
    run_dir = new_run_dir(STEP, exp["model"], (tag or exp["tag"]) + suffix)
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings={**(read_run_card(run_dir) or {}).get("settings", {}), **settings},
                   **experiment_entry(exp["file"]), inputs=[*(file_entry(f) for f in papers_files), file_entry(template_file)],
                   expected={STEP: len(ids)}, upstream_runs=shards["runs"])
    template = template_file.read_text(encoding="utf-8")
    texts = {pid: [c["text"] for c in shards["candidates"][pid]] for pid in ids}

    def answer(b: int, batch: list[str]) -> list[dict]:
        with ThreadPoolExecutor(max_workers=exp["workers"]) as pool_:
            return list(pool_.map(lambda pid: judged_row(exp, template, pid, pool, texts[pid], b), batch))

    append_batches(run_dir / VERDICTS_FILE, plan_batches(ids, exp["batch_size"]), lambda pid: (pid,), answer, STEP,
                   VERDICT_COLUMNS, row_key=lambda r: (r["paper_id"],))
    written = {STEP: count_rows(run_dir / VERDICTS_FILE)}
    if written != {STEP: len(ids)}:
        raise RunConfigError(f"{run_ref(run_dir)}: rows written {written}, expected {len(ids)}: the run is not complete")
    labels, cost, tokens = Counter(), 0.0, Counter()
    for r in iter_jsonl_resume(run_dir / VERDICTS_FILE):
        labels.update(r["labels"])
        cost += float(r["usage"].get("cost") or 0)
        tokens.update({k: int(r["usage"].get(k) or 0) for k in ("prompt_tokens", "completion_tokens")})
    card = write_run_card(run_dir, written=written, label_counts=dict(sorted(labels.items())), cost_usd=round(cost, 4),
                          tokens=dict(tokens))
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    compress_jsonl(run_dir / VERDICTS_FILE)
    print(json.dumps({"run": str(run_dir), "papers": len(ids), "labels": dict(labels), "cost_usd": round(cost, 4)}))
    return run_dir
