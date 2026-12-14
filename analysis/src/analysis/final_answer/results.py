"""What a final_answer run writes and how it is read back: the files, every column with its meaning, the loaders and
the run's README.

    data/runs/final_answer/<date>_<model>_<tag>/labels.jsonl    one row per reply a reader read (LABEL_COLUMNS)
                                                readers.jsonl   the readers' lines as they wrote them, in item order
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.config import runs_dir
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.provenance import code_changes_lines
from shared_core.common.runs import COMPLETE, UpstreamError, model_slug, read_run_card, resolve_run, run_ref

from ..common.replies import NONE

STEP = "final_answer"
LABELS_FILE, READERS_FILE = "labels.jsonl", "readers.jsonl"
LABEL_COLUMNS = {
    "paper_id": "the paper",
    "order": "which of the paper's orders of the names question the reply answers (the choose run's order), from 0",
    "finish_reason": "the reply's finish reason: stop, or length (cut at the token limit: its last paragraph is unfinished)",
    "n_paragraphs": "the reply's paragraphs: its lines that are not blank (common/replies.py, PARAGRAPH_RULE)",
    "text_sha256": "the sha256 of the reply as written (UTF-8): the score analysis refuses a label whose reply has another text",
    "final": f"the reader's label: the number (from 1) of the paragraph that is the model's final answer, or \"{NONE}\" when "
             "its final answer is that it is sure of no name",
    "cut_before_final": "true when the reply was cut at the token limit before it gave the final answer it was leading up "
                        "to; final is then the paragraph holding the names it had given",
}
READER_COLUMNS = {"item": "the item's number in the export (labels.jsonl row number, from 0)",
                  "final": "as the reader wrote it", "cut_before_final": "as the reader wrote it"}


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete final_answer run; UpstreamError for a run of another step, a missing or incomplete run."""
    d = resolve_run(ref)
    card = read_run_card(d)
    if not run_ref(d).startswith(f"{STEP}/") or not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there")
    return d


def run_of_tag(tag: str, model: str) -> Path:
    """The one complete final_answer run ``<date>_<model>_<tag>``, whatever its date; UpstreamError when there is none
    or more than one (as starts_choice finds a step's run by its tag: when a third folder needs this, it moves into the
    core)."""
    mine = [p for p in sorted(runs_dir(STEP).glob("*")) if p.is_dir() and p.name.split("_", 2)[1:] == [model_slug(model), tag]]
    done = [p for p in mine if (read_run_card(p) or {}).get("status") == COMPLETE]
    if len(done) != 1:
        raise UpstreamError(f"{len(done)} complete runs tagged {tag} of {model} under {STEP}/ (exactly one is needed)"
                            + (": " + ", ".join(run_ref(p) for p in done) if done else ""))
    return done[0]


def load_labels(ref: str | Path) -> dict:
    """A complete run's labels: ``{"card", "labels": {(paper_id, order): row}}`` (LABEL_COLUMNS). Refused
    (UpstreamError): a missing file, a row without a column, a reply labelled twice, another number of rows than
    run.json recorded."""
    d = complete_run_dir(ref)
    card = read_run_card(d)
    if not (d / LABELS_FILE).exists():
        raise UpstreamError(f"{run_ref(d)}: the complete run has no {LABELS_FILE}")
    labels: dict[tuple[str, int], dict] = {}
    for r in iter_jsonl_resume(d / LABELS_FILE):
        if set(r) != set(LABEL_COLUMNS):
            raise UpstreamError(f"{run_ref(d)}: a row of {LABELS_FILE} has not exactly the columns {list(LABEL_COLUMNS)}")
        key = (r["paper_id"], r["order"])
        if key in labels:
            raise UpstreamError(f"{run_ref(d)}: paper {key[0]}, order {key[1]} is labelled twice in {LABELS_FILE}")
        labels[key] = r
    counted = (card.get("written") or {}).get("labels")
    if len(labels) != counted:
        raise UpstreamError(f"{run_ref(d)}: {len(labels)} labels, run.json recorded {counted}")
    return {"card": card, "labels": labels}


def run_readme(card: dict) -> str:
    s, w = card.get("settings") or {}, card.get("written") or {}

    def table(columns: dict) -> list[str]:
        return ["| Column | Meaning |", "|---|---|", *(f"| `{k}` | {v} |" for k, v in columns.items()), ""]
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "analysis final_answer (analysis/src/analysis/final_answer/README.md): for every reply of the names question "
        "that holds more than \"none\" or one clean line of names, the paragraph a reader (a Claude subagent) judged to "
        "be the model's final answer. Read by the score analysis. CPU only; the true authors are never read.", "",
        f"- status: {card.get('status')}; model: {s.get('model')}; choose runs: {s.get('folder')}:{s.get('choose_tag')} "
        f"({s.get('shards')} shards; read: {s.get('read_shards')})",
        f"- replies of those runs: {s.get('replies')}; read by a reader: {w.get('labels')} in {s.get('batches')} batch(es) of "
        f"up to {s.get('batch_size')}",
        f"- labels: {card.get('label_counts')}",
        f"- scope: {s.get('scope_rule')}",
        f"- paragraphs: {s.get('paragraph_rule')}",
        f"- the readers' instructions: {s.get('instructions')} (sha256 {str(s.get('instructions_sha256'))[:8]})",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        f"## `{LABELS_FILE}`, one row per reply read", "", *table(LABEL_COLUMNS),
        f"## `{READERS_FILE}`, the readers' lines", "", *table(READER_COLUMNS),
    ] + code_changes_lines(card))
