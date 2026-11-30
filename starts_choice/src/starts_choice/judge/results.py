"""What a judge run writes and how it is read back: the labels, the file, every column, the loader and the README.

    data/runs/judge/<date>_<model>_<tag>/verdicts.jsonl.gz   one row per paper: the label of each of its candidates
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref

STEP = "judge"
VERDICTS_FILE = "verdicts.jsonl"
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
    "batch_index": "the batch of papers the row was written in (the unit a stopped run resumes at)",
    "pool": "the pool of the candidates (the answer runs')",
    "n_candidates": "the candidates judged: the paper's whole pool, in order",
    "labels": "per candidate (in the pool's order) its label: " + "; ".join(f"{k} = {v}" for k, v in LABEL_MEANING.items()),
    "names": "per candidate: for names_plus_text the author names the judge read out of the text, as written, in order; else null",
    "raw": "the judge's answer as returned (the JSON text), unparsed",
    "judge_model": "the model the service reports having answered",
    "response_id": "the service's id of the response",
    "finish_reason": "why the judge's answer ended (stop; length = cut at max_tokens, which the parse then refuses)",
    "usage": "the service's usage of the accepted call: prompt and completion tokens, reasoning tokens and cost in USD where it reports them",
    "attempts": "calls made for this paper: 1, or more when an answer did not parse or did not cover every candidate once",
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
        f"{s.get('reasoning_effort')}, max_tokens {s.get('max_tokens')}",
        f"- candidates: the answer runs tagged {s.get('answer_tag')} ({s.get('shards')} shards), pool {s.get('pool')}",
        f"- written: {card.get('written')}",
        f"- labels: {card.get('label_counts')}; cost (USD, as the service reported): {card.get('cost_usd')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Columns", "", f"`{VERDICTS_FILE}.gz`, one row per paper:", "", "| Column | Meaning |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in VERDICT_COLUMNS.items()), "",
    ])
