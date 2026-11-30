"""The judge step (starts_choice/docs/designdoc.md, step 2), ``run_judge``: every candidate of the complete answer runs
named by the experiment file is read by a hosted model through OpenRouter (client.py) and labelled (results.LABELS):
one request a paper, its whole pool in the pool's order, the answer bound to a JSON schema. The judge is sent the
candidates' texts only: no title, no true authors. Nothing is scored here. Every answer costs money: the run is made
only when the user asked for it (experiments.md).

Two ways to ask (``mode``): ``sync``, one call a paper, ``workers`` at once (a first look, a few stragglers); ``batch``,
the papers submitted as batches of ``batch_size`` requests at the service's batch price, polled every
``poll_seconds`` until they are done.

So that no answer is paid for twice or lost (code review, 2026-11-30):
- every answer received is written to calls.jsonl at once, accepted or not, with the usage the service reports; the
  run's cost counts all of them (a single call reports its own cost; a batch reports one cost for all its requests,
  in its fetched row of batches.jsonl);
- an accepted answer becomes its paper's row of verdicts.jsonl at once, so a run that stops keeps every paper it has;
- a batch is written to batches.jsonl before it is submitted and again when its id is known; a resumed run polls the
  batches still open instead of submitting their papers again; a submit is sent again only when the service says it
  did not take it (408, 429);
- a finished batch's results are read whole and counted against the batch's own counts before anything is recorded:
  if they are not all there, the run stops instead of taking the missing papers for unanswered;
- an answer is accepted when it parses, codes every candidate once by its number with a known letter, and gives the
  names of every candidate coded names_plus_text; else the paper is asked again, at most ``max_attempts`` times in
  all (counted over resumes, from calls.jsonl), and then the run stops (JudgeAnswerError): no paper is ever written
  with a guessed label.
The same command continues a stopped run. How it is asked (OPERATIONAL: the mode, the attempts, the workers, the batch
size, the timeouts) may change between resumes; what is asked (the judge model, the prompt, the answer runs) may not.
``--accept-code-change REASON`` continues a run after a code change that does not change what is asked.

Refused: an experiment file with a key missing or unknown or a value out of range; answer runs that do not fit
(answer.results.load_shards); a run folder holding other settings; a submission that was written but never confirmed
(``drop_unconfirmed`` says it never reached the service, and is written down once); results that are not the batch's.
"""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import yaml
from shared_core.common.config import ConfigError, check_keys, model_spec, path
from shared_core.common.files import compress_jsonl, iter_jsonl_resume, sha256_file, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)

from ..answer.results import load_inputs, load_shards
from . import client
from .answers import SCHEMA, prompt_text
from .book import Book
from .results import BATCHES_FILE, CALLS_FILE, STEP, VERDICTS_FILE, run_readme

FOLDER = Path(__file__).resolve().parents[3]                 # starts_choice/
EXPERIMENTS_DIR, PROMPTS_DIR = FOLDER / "config" / "experiments", FOLDER / "config" / "prompts"
SYNC, BATCH = "sync", "batch"
MODES = (SYNC, BATCH)
EFFORTS = ("low", "medium", "high")
COUNTS = ("shards", "max_tokens", "max_attempts", "workers", "batch_size", "call_tries", "unknown_looks")
SECONDS = ("timeout_seconds", "retry_pause_seconds", "poll_seconds")
OPERATIONAL = ("mode", "max_attempts", "workers", "batch_size", "call_tries", "unknown_looks", *SECONDS)   # how it is asked: may change on a resume
KEYS = ("description", "step", "tag", "model", "answer_tag", "shards", "papers", "judge_model", "prompt", "reasoning_effort",
        "max_tokens", *OPERATIONAL)
class JudgeAnswerError(RuntimeError):
    """Papers whose answers did not pass the checks after every attempt."""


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
    for k in SECONDS:
        if isinstance(exp[k], bool) or not isinstance(exp[k], (int, float)) or exp[k] <= 0:
            raise ConfigError(f"{file.name}: {k} must be a number of seconds above 0")
    if exp["reasoning_effort"] not in EFFORTS:
        raise ConfigError(f"{file.name}: reasoning_effort is one of {EFFORTS}")
    if exp["mode"] not in MODES:
        raise ConfigError(f"{file.name}: mode is one of {MODES}")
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


def ask_sync(book: Book, bodies: dict[str, dict], model: str, net: client.Net, workers: int) -> None:
    """One call a paper, ``workers`` at once; each answer is recorded as it arrives. When the round cannot go on (a
    call without an answer after its tries, client.JudgeCallError: out of credit, a wrong key, the service down; Ctrl-C;
    an error while recording), the calls not yet started are dropped, so nothing more is bought; the calls under way
    are waited for and recorded (they are paid for); then the error is raised.

    The loop waits with ``wait`` on the futures still pending and leaves it at the first failure: a future cancelled
    by ``shutdown(cancel_futures=True)`` is never reported to a waiter, so a loop that kept waiting for all of them
    (``as_completed``) would hang."""
    failed, recorded = None, set()
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = {pool.submit(client.chat, {"model": model, **body}, net): pid for pid, body in bodies.items()}
    place = {fut: i for i, fut in enumerate(futures)}       # answers that arrive together are recorded in the papers' order

    def keep(fut) -> None:
        pid = futures[fut]
        if pid in recorded:
            return
        recorded.add(pid)
        book.record(pid, SYNC, fut.result())

    try:
        pending = set(futures)
        while pending and failed is None:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in sorted(done, key=place.get):
                try:
                    keep(fut)
                except client.JudgeCallError as e:
                    failed = failed or e
    except BaseException as e:                              # Ctrl-C, or the files could not be written
        failed = failed or e
    finally:
        if failed is not None:
            pool.shutdown(wait=False, cancel_futures=True)  # nothing queued is started any more
            for fut in futures:                             # what was under way: wait for it and keep its answer
                if not fut.cancelled():
                    try:
                        keep(fut)
                    except BaseException:                   # noqa: BLE001 (the first error is the one raised)
                        pass
        pool.shutdown(wait=True)
    if failed is not None:
        raise failed


def submit_batches(book: Book, bodies: dict[str, dict], model: str, net: client.Net, batch_size: int) -> None:
    """The papers of ``bodies`` submitted as batches of ``batch_size`` requests, each written to batches.jsonl before
    it leaves (submitting) and when its id is known (submitted). A submit the service refused (a 4xx: it holds
    nothing) is written as dropped before the error is raised; one that may have been taken stays unconfirmed."""
    pids = list(bodies)
    for start in range(0, len(pids), batch_size):
        chunk, key = pids[start:start + batch_size], uuid.uuid4().hex[:12]
        book.event("submitting", key, paper_ids=chunk)
        try:
            out = client.submit_batch(model, [{"custom_id": pid, "body": bodies[pid]} for pid in chunk], net)
        except client.JudgeCallError as e:
            if e.taken is False:
                book.event("dropped", key, status=f"refused by the service: {e}"[:300])
            raise
        book.event("submitted", key, batch_id=out["id"], status=out.get("status"), request_counts=out.get("request_counts"))
        print(f"[{STEP}] batch {out['id']} submitted: {len(chunk)} papers")


def batch_entries(batch_id: str, papers: list[str], state: dict, net: client.Net) -> dict[str, dict]:
    """The results of a finished batch by paper, read whole and checked against the batch's own counts BEFORE anything
    is recorded (code review P1): they must be exactly ``completed + failed`` entries, each of another paper of this
    batch. Else nothing is recorded and the run stops (client.JudgeCallError): a paper whose result was not read is
    never taken for unanswered and bought again."""
    counts = state.get("request_counts") or {}
    expected = int(counts.get("completed") or 0) + int(counts.get("failed") or 0)
    entries = client.batch_results(batch_id, net) if expected else []
    ids = [e.get("custom_id") for e in entries]
    if len(ids) != expected or len(set(ids)) != len(ids) or not set(ids) <= set(papers):
        raise client.JudgeCallError(
            f"batch {batch_id}: {len(ids)} results read ({len(set(ids))} different papers, {len(set(ids) - set(papers))} not of "
            f"this batch), the service counts {expected} (completed + failed of {counts}). Nothing was recorded; the same "
            "command reads the batch again")
    return dict(zip(ids, entries))


def collect_batches(book: Book, net: client.Net, poll_seconds: float, unknown_looks: int) -> None:
    """Wait for every open batch and record its results (``batch_entries``): one answer a request; a request the
    service reports as failed, and a request without a result in a batch that is done (the batch failed, expired or
    was cancelled, or its counts say so), count as an answer that did not come (an attempt of the paper). A request
    already recorded from this batch is not recorded again (a run killed before the batch's fetched row was written).
    A batch the service does not know after ``unknown_looks`` looks stops the run."""
    open_ = {key: b for key, b in book.batches().items() if b["batch_id"] and not b["fetched"]}
    unknown = Counter()
    while open_:
        for key, b in list(open_.items()):
            bid = b["batch_id"]
            state = client.get_batch(bid, net)
            if state is None:
                unknown[key] += 1
                if unknown[key] >= unknown_looks:
                    raise client.JudgeCallError(f"batch {bid} is not known to the service after {unknown_looks} looks")
                continue
            if state.get("status") not in client.BATCH_DONE:
                continue
            by_paper = batch_entries(bid, b["paper_ids"], state, net)
            for pid in b["paper_ids"]:
                if pid in book.done or (pid, bid) in book.answered:
                    continue
                e = by_paper.get(pid)
                body = ((e or {}).get("response") or {}).get("body") or {}
                if e is None:
                    book.record(pid, bid, None, error=f"no result for this request (the batch is {state['status']})")
                elif e.get("error") or not body.get("choices"):
                    book.record(pid, bid, None, error=json.dumps(e.get("error") or body)[:500])
                else:
                    book.record(pid, bid, client.completion(body))
            book.event("fetched", key, batch_id=bid, status=state["status"], request_counts=state.get("request_counts"),
                       usage=state.get("usage"))
            print(f"[{STEP}] batch {bid} {state['status']}: {len(by_paper)} results")
            del open_[key]
        if open_:
            time.sleep(poll_seconds)


def run_judge(exp_name: str | Path, limit: int | None = None, tag: str | None = None, mode: str | None = None,
              accept_code_change: str | None = None, drop_unconfirmed: bool = False) -> Path:
    """The judge run of an experiment file; ``limit``: only the first N papers of the inputs, into the run
    ``<tag>-smokeN``; ``mode``: sync or batch instead of the experiment file's. The same command continues a stopped
    run and does nothing on a complete one. ``drop_unconfirmed``: a submission written to batches.jsonl whose id never
    came back is taken as never having reached the service (else the run refuses). Returns its folder."""
    exp = load_experiment(exp_name)
    mode = mode or exp["mode"]
    if mode not in MODES:
        raise ConfigError(f"mode is one of {MODES}, got {mode!r}")
    papers_files = [path("data") / "inputs" / f for f in exp["papers"]]
    ids = [p["paper_id"] for p in load_inputs(papers_files)]
    shards = load_shards(exp["answer_tag"], exp["shards"], exp["model"], ids)
    pool = shards["settings"]["pool"]
    suffix = "" if limit is None else f"-{default_tag(limit)}"
    ids = ids if limit is None else ids[:limit]
    template_file = PROMPTS_DIR / exp["prompt"]
    settings = {"answer_tag": exp["answer_tag"], "shards": exp["shards"], "answer_runs": shards["runs"], "model": exp["model"],
                "pool": pool, "judge_model": exp["judge_model"], "prompt": exp["prompt"], "prompt_sha256": sha256_file(template_file),
                "reasoning_effort": exp["reasoning_effort"], "max_tokens": exp["max_tokens"], "limit": limit, "n_papers": len(ids),
                **{k: exp[k] for k in OPERATIONAL}, "mode": mode}
    run_dir = new_run_dir(STEP, exp["model"], (tag or exp["tag"]) + suffix)
    if finished_with_settings(run_dir, settings, ignore=OPERATIONAL):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, ignore=OPERATIONAL, accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings={**(read_run_card(run_dir) or {}).get("settings", {}), **settings},
                   **experiment_entry(exp["file"]), inputs=[*(file_entry(f) for f in papers_files), file_entry(template_file)],
                   expected={STEP: len(ids)}, upstream_runs=shards["runs"])
    template = template_file.read_text(encoding="utf-8")
    texts = {pid: [c["text"] for c in shards["candidates"][pid]] for pid in ids}
    book = Book(run_dir, ids, pool, {pid: len(t) for pid, t in texts.items()})
    unconfirmed = [key for key, b in book.batches().items() if not b["batch_id"] and not b["dropped"]]
    if unconfirmed and not drop_unconfirmed:
        raise RunConfigError(f"{run_ref(run_dir)}: {len(unconfirmed)} submission(s) were written to {BATCHES_FILE} but their batch id "
                             "never came back, so the service may or may not hold them. Look at the account's batches "
                             "(starts_choice/scripts/judge/batches.py); then continue with --drop-unconfirmed if none of "
                             "them is there.")
    for key in unconfirmed:                                   # the user's word, written once: later resumes need no flag
        book.event("dropped", key, status="the user: it never reached the service (--drop-unconfirmed)")
    net = client.Net(exp["timeout_seconds"], exp["call_tries"], exp["retry_pause_seconds"])
    while True:
        collect_batches(book, net, exp["poll_seconds"], exp["unknown_looks"])   # the batches a stopped run left open, then this run's
        pending = [pid for pid in ids if pid not in book.done]
        if not pending:
            break
        spent = [pid for pid in pending if book.attempts[pid] >= exp["max_attempts"]]
        if spent:
            raise JudgeAnswerError(f"{len(spent)} paper(s) have no usable answer after {exp['max_attempts']} answers each (the "
                                   f"first: {spent[0]}; why: {CALLS_FILE}). Every other answer is kept; raise max_attempts to ask again.")
        bodies = {pid: client.request_body(prompt_text(template, texts[pid]), SCHEMA, exp["max_tokens"], exp["reasoning_effort"])
                  for pid in pending}
        print(f"[{STEP}] {len(pending)} of {len(ids)} papers to ask ({mode})")
        if mode == SYNC:
            ask_sync(book, bodies, exp["judge_model"], net, exp["workers"])
        else:
            submit_batches(book, bodies, exp["judge_model"], net, exp["batch_size"])
    labels, tokens, cost_sync, calls = Counter(), Counter(), 0.0, Counter()
    for r in iter_jsonl_resume(run_dir / VERDICTS_FILE):
        labels.update(r["labels"])
    for r in iter_jsonl_resume(run_dir / CALLS_FILE):
        calls["accepted" if r["accepted"] else "refused"] += 1
        tokens.update({k: int(r["usage"].get(k) or 0) for k in ("prompt_tokens", "completion_tokens")})
        if r["source"] == SYNC:                               # a batch's answers carry no cost: the batch reports one for all
            cost_sync += float(r["usage"].get("cost") or 0)
    fetched = [e for e in book.events if e["event"] == "fetched"]
    cost_batch = sum(float((e["usage"] or {}).get("cost") or 0) for e in fetched)
    card = write_run_card(run_dir, written={STEP: len(book.done)}, label_counts=dict(sorted(labels.items())), calls=dict(calls),
                          cost_usd=round(cost_sync + cost_batch, 4), cost_sync_usd=round(cost_sync, 4),
                          cost_batch_usd=round(cost_batch, 4), tokens=dict(tokens),
                          batches={"fetched": len(fetched), "statuses": dict(Counter(e["status"] for e in fetched))})
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    for name in (VERDICTS_FILE, CALLS_FILE, BATCHES_FILE):
        if (run_dir / name).exists():
            compress_jsonl(run_dir / name)
    print(json.dumps({"run": str(run_dir), "papers": len(ids), "labels": dict(labels), "calls": dict(calls),
                      "cost_usd": round(cost_sync + cost_batch, 4)}))
    return run_dir


def account_batches(exp_name: str | Path, limit: int) -> list[dict]:
    """The account's latest batches at the service, newest first (client.list_batches; free), asked with the experiment
    file's timeouts: what to look at when a submission's id never came back."""
    exp = load_experiment(exp_name)
    return client.list_batches(client.Net(exp["timeout_seconds"], exp["call_tries"], exp["retry_pause_seconds"]), limit)
