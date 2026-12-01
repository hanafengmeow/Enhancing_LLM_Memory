"""What a judge run writes and how it is read back: the labels, the files, every column, the loader and the README.

    data/runs/judge/<date>_<model>_<tag>/verdicts.jsonl.gz   one row per paper: the label of each of its candidates
    data/runs/judge/<date>_<model>_<tag>/calls.jsonl.gz      one row per answer received, accepted or not (what was paid for)
    data/runs/judge/<date>_<model>_<tag>/batches.jsonl.gz    one row per event of a submitted batch (batch mode only)
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.config import runs_dir
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import COMPLETE, UpstreamError, model_slug, read_run_card, resolve_run, run_ref

STEP = "judge"
VERDICTS_FILE, CALLS_FILE, BATCHES_FILE = "verdicts.jsonl", "calls.jsonl", "batches.jsonl"
NAMES, NAMES_PLUS_TEXT, NO_NAMES, BROKEN = "names", "names_plus_text", "no_names", "broken"
LABELS = (NAMES, NAMES_PLUS_TEXT, NO_NAMES, BROKEN)
LABEL_MEANING = {
    NAMES: "a list of author names and nothing else",
    NAMES_PLUS_TEXT: "a list of author names and other words (an opening sentence, a remark, text in another language)",
    NO_NAMES: "no author names: the authors are said to be unknown, more information is asked for, or it is about something else",
    BROKEN: "not usable as names: a degenerate repetition, a fragment that is no name, gibberish",
}

VERDICT_COLUMNS = {
    "paper_id": "the paper",
    "pool": "the pool of the candidates (the answer runs')",
    "n_candidates": "the candidates judged: the paper's whole pool, in order",
    "labels": "per candidate (in the pool's order) its label: " + "; ".join(f"{k} = {v}" for k, v in LABEL_MEANING.items()),
    "names": "per candidate: for names_plus_text the author names the judge read out of the text, as written, in order; else null",
    "raw": "the judge's answer as returned (the JSON text), unparsed",
    "judge_model": "the model the service reports having answered",
    "response_id": "the service's id of the response",
    "finish_reason": "why the judge's answer ended (stop; length = cut at max_tokens, which the parse then refuses)",
    "usage": "the service's usage of the accepted call: prompt and completion tokens, reasoning tokens and cost in USD where it reports them",
    "attempts": "answers received for this paper up to the accepted one: 1, or more when an answer did not parse or did not cover every candidate once",
    "source": "how the accepted answer was asked: sync (one call), or the id of the batch it came back in",
}
CALL_COLUMNS = {
    "paper_id": "the paper",
    "attempt": "which answer of this paper it is, from 1",
    "source": "sync (one call), or the id of the batch",
    "accepted": "true when the answer passed the checks and became the paper's verdict row",
    "why": "why it was not accepted (the parser's message, or that no answer came); null when accepted",
    "raw": "the judge's answer as returned; null when no answer came",
    "judge_model": "the model the service reports having answered",
    "response_id": "the service's id of the response",
    "finish_reason": "why the answer ended",
    "usage": "the service's usage of this call (tokens, cost in USD where it reports it): a refused answer was paid for too",
    "error": "the service's error for this request (a failed request of a batch, a batch that failed or expired); null otherwise",
}
BATCH_COLUMNS = {
    "event": "submitting (written before the request leaves), submitted (the service's id is known), fetched (its results were read), dropped (the submission did not reach the service: the service refused it, or the user said so with --drop-unconfirmed)",
    "key": "the local name of the submission: it joins the events of one batch",
    "batch_id": "the service's id of the batch; null in a submitting row",
    "paper_ids": "the papers of the batch (submitting row); null in the other rows",
    "time": "when the event was written (UTC, ISO)",
    "status": "the batch's status at the event: as the service returned it at the submit; completed, failed, expired or cancelled when fetched; why, when dropped",
    "request_counts": "the service's counts of the batch's requests (total, completed, failed); null in a submitting row",
    "usage": "the service's usage of the whole batch, when it reports one (fetched row); else null",
}


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete judge run; UpstreamError for a run of another step, a missing or incomplete run."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (its runs are {STEP}/<run id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there (run.json status {card.get('status') if card else None!r})")
    return d


def run_of_tag(tag: str, model: str) -> Path:
    """The one complete judge run tagged ``tag`` of ``model`` (the answer runs' model), whatever its date. UpstreamError
    when there is none or more than one."""
    done = [p for p in sorted(runs_dir(STEP).glob("*")) if p.is_dir() and p.name.split("_", 2)[1:] == [model_slug(model), tag]
            and (read_run_card(p) or {}).get("status") == COMPLETE]
    if len(done) != 1:
        raise UpstreamError(f"{len(done)} complete runs tagged {tag} under {STEP}/ (exactly one is needed)"
                            + (": " + ", ".join(run_ref(p) for p in done) if done else ""))
    return done[0]


def load_verdicts(ref: str | Path) -> dict:
    """A complete run's verdicts: ``{"card", "verdicts": {paper: row}}``. Refused (UpstreamError): a missing file, a
    paper twice, a row whose labels are not one per candidate or not of LABELS, another number of rows than run.json
    recorded."""
    d = complete_run_dir(ref)
    card = read_run_card(d)
    if not (d / VERDICTS_FILE).exists() and not (d / (VERDICTS_FILE + ".gz")).exists():
        raise UpstreamError(f"{run_ref(d)}: the complete run has no {VERDICTS_FILE}.gz here; fetch it: "
                            f"python core/scripts/fetch.py --experiment starts_choice --runs {run_ref(d)}")
    out = {}
    for r in iter_jsonl_resume(d / VERDICTS_FILE):
        if r["paper_id"] in out:
            raise UpstreamError(f"{run_ref(d)}: two rows of paper {r['paper_id']}")
        if len(r["labels"]) != r["n_candidates"] or len(r["names"]) != r["n_candidates"] or set(r["labels"]) - set(LABELS):
            raise UpstreamError(f"{run_ref(d)}: paper {r['paper_id']} does not hold one label of {LABELS} per candidate")
        out[r["paper_id"]] = r
    recorded = (card.get("written") or {}).get(STEP)
    if len(out) != recorded:
        raise UpstreamError(f"{run_ref(d)}: {len(out)} rows, run.json recorded {recorded}")
    return {"card": card, "verdicts": out}


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its settings, the counts, the file with every column."""
    s = card.get("settings") or {}
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "starts_choice, the judge step (starts_choice/docs/designdoc.md, step 2): every candidate of the answer runs read "
        "by a hosted model through OpenRouter and labelled as author names, names with other words, no names, or broken. "
        "The judge sees the candidates' texts only: no title, no true authors. Nothing is scored here.", "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')}; limit: {s.get('limit')}",
        f"- judge: {s.get('judge_model')}, prompt {s.get('prompt')} ({str(s.get('prompt_sha256'))[:8]}), reasoning effort "
        f"{s.get('reasoning_effort')}, max_tokens {s.get('max_tokens')}; asked in mode {s.get('mode')}",
        f"- candidates: the answer runs tagged {s.get('answer_tag')} ({s.get('shards')} shards), pool {s.get('pool')}",
        f"- written: {card.get('written')}",
        f"- labels: {card.get('label_counts')}",
        f"- answers received: {card.get('calls')}; tokens: {card.get('tokens')}; batches: {card.get('batches')}",
        f"- cost of every answer received, accepted or not (USD, as the service reported): {card.get('cost_usd')} "
        f"(single calls {card.get('cost_sync_usd')}, batches {card.get('cost_batch_usd')})",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Columns", "", f"`{VERDICTS_FILE}.gz`, one row per paper:", "", "| Column | Meaning |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in VERDICT_COLUMNS.items()), "",
        f"`{CALLS_FILE}.gz`, one row per answer received:", "", "| Column | Meaning |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in CALL_COLUMNS.items()), "",
        f"`{BATCHES_FILE}.gz`, one row per event of a batch (batch mode):", "", "| Column | Meaning |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in BATCH_COLUMNS.items()), "",
    ])
