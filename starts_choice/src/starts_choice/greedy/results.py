"""What a greedy run writes and how it is read back: the names, the file, every column with its meaning, the loaders
of one run and of a set of shard runs, and the run's README.

    data/runs/greedy/<date>_<model>_<tag>[-s<i>of<n>]/greedy.jsonl.gz   one row per paper

A sharded run is ``n`` runs of their own, each complete by itself (tag ``<tag>-s<i>of<n>``); nothing merges them:
``load_shards`` reads them as one after checking them against each other and against the input's papers.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.answer_runs.rows import checked_rows
from shared_core.common.files import iter_jsonl_resume, stored_path
from shared_core.common.provenance import code_changes_lines
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref
from shared_core.common.shards import take_shard

from ..common import tagged_runs

STEP = "greedy"
GREEDY_FILE = "greedy.jsonl"
PER_SHARD = ("shard", "n_papers")                    # the settings that differ between the shards of one run
GREEDY_COLUMNS = {
    "paper_id": "the paper",
    "batch_index": "which batch answered it (0, 1, ...; batch_size papers each, in the order of the run's papers; in a shard run, the shard's batches)",
    "text": "the answer as the model wrote it: token_ids decoded with special tokens left out",
    "finish_reason": "stop (the model wrote a stop token) or length (cut at max_new_tokens)",
    "prompt_tokens": "tokens of the open question in the model's chat template (the prefix of the scoring pass)",
    "token_ids": "the generated ids before the first stop token, in order; the stop token is not included and no pad token ever is; [] for an empty answer",
    "stop_token_id": "the stop token the model wrote (one of the generation_config's stop tokens or of the chat template's turn-end tokens, common.decoding.turn_end_ids); null when cut at max_new_tokens",
    "token_logps": "the log probability of each id of token_ids, in order: log softmax (float32) of the logits at the position before the token, from one teacher-forced forward pass over the question followed by the ids (not the generation's own logits); the stop token is not among them",
    "n_scored": "the tokens scored: len(token_ids) = len(token_logps); 0 for an empty answer",
    "logp_sum": "the sum of token_logps (log p of the answer's tokens given the question, the end not included); 0.0 for an empty answer",
    "logp_mean": "logp_sum / n_scored; null for an empty answer (no token to average)",
    "stop_logp": "the log probability of the stop token the model wrote, at its position (its own probability, not a sum over end tokens), from the same forward pass; null when cut at max_new_tokens",
}


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete greedy run holding its file; UpstreamError for a run of another step, a missing or
    incomplete run, a missing file."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (its runs are {STEP}/<run id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there (run.json status {card.get('status') if card else None!r})")
    if not stored_path(d / GREEDY_FILE).exists():
        raise UpstreamError(f"{run_ref(d)}: the complete run has no {GREEDY_FILE}.gz here; fetch it: "
                            f"python core/scripts/fetch.py --experiment starts_choice --runs {run_ref(d)}")
    return d


def load_run(ref: str | Path, columns: tuple[str, ...] | None = None) -> dict:
    """A complete run's rows by paper: ``{"card", "rows": {paper: row}}``, read as a stream; with ``columns`` a row keeps
    only those once it is checked. Refused: a row without a column of GREEDY_COLUMNS (RowSchemaError; an extra column
    is allowed), a paper twice, another number of rows than run.json recorded (``written.papers``) (UpstreamError)."""
    d = complete_run_dir(ref)
    card = read_run_card(d)
    out = {"card": card, "rows": {}}
    for r in checked_rows(iter_jsonl_resume(d / GREEDY_FILE), GREEDY_COLUMNS, f"{run_ref(d)}/{GREEDY_FILE}"):
        if r["paper_id"] in out["rows"]:
            raise UpstreamError(f"{run_ref(d)}: paper {r['paper_id']} twice in {GREEDY_FILE}")
        out["rows"][r["paper_id"]] = r if columns is None else {k: r[k] for k in columns}
    recorded = (card.get("written") or {}).get("papers")
    if len(out["rows"]) != recorded:
        raise UpstreamError(f"{run_ref(d)}: {len(out['rows'])} rows, run.json recorded {recorded}")
    return out


def load_shards(tag: str, n_shards: int, model: str, paper_ids: list[str], columns: tuple[str, ...] | None = None) -> dict:
    """The shard runs of ``tag`` (common.tagged_runs.shard_runs; ``n_shards`` 1: the unsharded run) read as one:
    ``{"runs", "ignored", "settings": the settings they share, "rows": {paper: row}}``. Refused (UpstreamError): a shard
    missing or incomplete; settings that differ between the shards; a shard whose papers are not exactly its share of
    ``paper_ids`` (the inputs' papers in the order read: shard i holds papers i-1, i-1+n, ...)."""
    dirs, ignored = tagged_runs.shard_runs(STEP, tag, n_shards, model)
    out = {"runs": [run_ref(d) for d in dirs], "ignored": ignored, "settings": None, "rows": {}}
    for i, d in enumerate(dirs, start=1):
        run = load_run(d, columns)
        shared = {k: v for k, v in run["card"]["settings"].items() if k not in PER_SHARD}
        if out["settings"] is None:
            out["settings"] = shared
        elif shared != out["settings"]:
            keys = sorted(k for k in set(shared) | set(out["settings"]) if shared.get(k) != out["settings"].get(k))
            raise UpstreamError(f"{run_ref(d)} and {out['runs'][0]} differ in their settings: {keys}")
        expected = take_shard(paper_ids, None if n_shards == 1 else (i, n_shards))
        if sorted(run["rows"]) != sorted(expected):
            raise UpstreamError(f"{run_ref(d)} holds {len(run['rows'])} papers, not exactly the {len(expected)} of "
                                f"shard {i} of {n_shards} of the input")
        out["rows"].update(run["rows"])
    return out


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its settings and input, the file with every column, the accepted code changes."""
    s = card.get("settings") or {}
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "starts_choice, the greedy step (starts_choice/src/starts_choice/greedy/README.md): one greedy answer per paper, "
        "generated on its own (never a forced start), with its token ids and their log probabilities. Nothing is "
        "scored against the true authors here.", "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')}; shard: {s.get('shard')}; limit: {s.get('limit')}",
        f"- model: {s.get('model')} (revision {s.get('model_revision')})",
        f"- max_new_tokens {s.get('max_new_tokens')}; batch_size {s.get('batch_size')}; decoding {s.get('decoding')}",
        "- inputs: " + ", ".join(f"{e['file']} ({e['sha256'][:8]})" for e in card.get("inputs", [])),
        f"- written: {card.get('written')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Columns", "", f"`{GREEDY_FILE}.gz`, one row per paper:", "", "| Column | Meaning |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in GREEDY_COLUMNS.items()), "",
        *code_changes_lines(card),
    ])
