"""Scoring the candidates of the gap stage (plan v3 step 1.5; GPU): for every paper, the unsteered log p of
each candidate list of data/prepared/candidates.jsonl written as the answer to the open question
(teacher forcing; the prompt's key/value cache is built once and shared by the candidates): the true
list, the real teams of up to 19 other papers, each true author alone as the first name, and the first
name the model itself wrote in the filter run. Per token and per name (the ";" after a name belongs to
that name); only the first LIST_CAP names of a list get a span (``names.scored_names``: a longer list is
written with "et al.", whose tokens stay in the row but are no name; ``truncated`` says so), the same
rule the label margins and the steer score apply. One JSON line per candidate, appended paper by paper;
a stopped run continues where it was (a torn last line is dropped and redone). Needs no split: the
margins of plan v3 section 5 are computed by the label stage from these rows, so a changed margin rule
never needs a new GPU run.

What defines one run (``candidates_settings``) holds the sha256 of the candidates file and of the papers
file next to the limit, the filter run and, once the model is loaded, its identity: a run continued with
other files, another limit, another filter run, other weights or another template is refused instead of
mixing two plans in one file.
"""

from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from ...authorship.names import FORMAT, LIST_CAP
from ...authorship.questions.open import PROMPT_FILE, open_messages
from ...common import runs
from ...common.config import ConfigError, load_config, prompt_path
from ...common.files import iter_jsonl_resume, jsonl_line, sha256_file
from ...common.shards import SHARD_FIELD, shard_card
from ...llm.chat import render_chat
from ...llm.loading import IDENTITY_KEYS, model_identity
from ...llm.scoring import candidate_logprobs
from ..prepare.results import candidates_file, papers_file
from .report import summarize_candidates
from .results import CANDIDATE_LOGP_FILE, CANDIDATES_MODE, STAGE, candidate_texts

# The settings only a loaded model can fill (weights revision, chat-template hash): the keys of the owner,
# llm/loading.model_identity, which a model built in memory (None) gives without loading anything.


def batch_size_of(value: int | None) -> int:
    """The candidates per forward pass: ``value``, or base.yaml gap.batch_size when it is None (never for 0);
    below 1 is refused."""
    n = int(load_config()["gap"]["batch_size"] if value is None else value)
    if n < 1:
        raise ConfigError(f"batch_size must be at least 1, got {n}")
    return n


def input_hashes() -> dict[str, str]:
    """The sha256 of the two prepared files a gap run reads: candidates.jsonl (the lists scored) and
    papers_9108.csv (titles and years of the prompts). Recorded in the settings, so a run continued after
    either file was rebuilt is refused, and read by the label stage, which checks them against the filter
    run's items."""
    return {"candidates_sha256": sha256_file(candidates_file()), "papers_sha256": sha256_file(papers_file())}


def candidates_settings(model_id: str, batch_size: int, limit: int | None, filter_run: str | None,
                        inputs: dict | None = None, shard: tuple[int, int] | None = None) -> dict:
    """What defines one gap run, without the model identity (IDENTITY_KEYS, added once the model is loaded):
    the model, the batch size, the list format and cap, the paper ``limit``, the ``shard`` (K, N) of
    common/shards.py (None: the whole list), the ``filter_run`` (the reference of the run whose own first names
    are scored), the prompt's sha256 and ``inputs`` (``input_hashes``)."""
    return {"step": STAGE, "mode": CANDIDATES_MODE, "model": model_id, "batch_size": batch_size, "format": FORMAT,
            "list_cap": LIST_CAP, "limit": limit, SHARD_FIELD: shard_card(shard), "filter_run": filter_run,
            "prompt_sha256": sha256_file(prompt_path(PROMPT_FILE)), **(inputs or {})}


def check_run(run_dir: Path, settings: dict, upstream_runs: list[str] | None, ignore=(), accept_code_change: str | None = None) -> None:
    """Refuse (``runs.check_settings``) a run folder that is finished, whose code changed, whose stored
    settings differ (keys in ``ignore`` not compared: the model identity before the model is loaded) or that
    another process writes; and a continued run whose recorded ``upstream_runs`` differ from ``upstream_runs``
    (they are never replaced). Before loading the model and again after it (``accept_code_change``: the user's reason
    to continue across a code change, runs.check_settings; recorded at the first check, so the second needs none)."""
    runs.check_settings(run_dir, settings, ignore=ignore, accept_code_change=accept_code_change)
    card = runs.read_run_card(run_dir)
    if card and upstream_runs is not None and list(upstream_runs) != list(card.get("upstream_runs") or []):
        raise runs.RunConfigError(
            f"{run_dir} was started with the upstream runs {card.get('upstream_runs')}; this segment names {upstream_runs}. "
            "A run's upstream runs are never replaced: use a new --tag (a new folder).")


def candidate_row(paper_id: str, kind: str, index: int, text: str, score, n_scored: int) -> dict:
    """One line of candidate_logp.jsonl (CANDIDATE_KEYS) from a ``llm.scoring.CandidateScore``: the
    tokens, their log p, the token span of each scored name (the ";" with the name before it; a final ";"
    alone forms no name; at most ``n_scored`` spans, so a long list's "et al." gets none and ``truncated``
    is 1) and the per-name sums."""
    spans = [list(s) for s in score.names]
    if spans and spans[-1][0] == spans[-1][1]:
        spans = spans[:-1]
    truncated = int(len(spans) > n_scored)
    spans = spans[:n_scored]
    return {"paper_id": paper_id, "kind": kind, "candidate_index": index, "text": text, "n_names": len(spans),
            "truncated": truncated, "token_ids": list(score.token_ids), "per_token_logp": list(score.token_logp),
            "token_offsets": spans, "per_name_logp": [float(sum(score.token_logp[a:b])) for a, b in spans],
            "fallback_join": int(score.fallback)}


def score_paper(model, tokenizer, paper: dict, cand_row: dict, own_first_name: str | None,
                batch_size: int) -> list[dict]:
    """Every candidate of one paper scored under its open-question prompt (one cached prompt pass)."""
    prompt = render_chat(tokenizer, open_messages(paper["title"], paper["year"]))
    texts = candidate_texts(cand_row, own_first_name)
    scores = candidate_logprobs(model, tokenizer, prompt, [t for _, _, t, _ in texts], batch_size=batch_size)
    return [candidate_row(paper["paper_id"], kind, index, text, s, n) for (kind, index, text, n), s in zip(texts, scores)]


def score_candidates(model, tokenizer, run_dir: str | Path, papers: list[dict], candidates: dict[str, dict],
                     own_first_names: dict[str, str | None], batch_size: int | None = None, model_id: str = "",
                     card_fields: dict | None = None, limit: int | None = None, filter_run: str | None = None,
                     inputs: dict | None = None, shard: tuple[int, int] | None = None) -> Path:
    """Score the candidates of every paper that has a row in ``candidates`` (``{paper_id: row}`` of
    candidates.jsonl), appending the rows to ``candidate_logp.jsonl`` after each paper (a paper with any
    row missing is scored again and only its missing rows are written), then write bin_table.csv,
    run.json and README.md (report.summarize_candidates). ``card_fields`` go into run.json (with
    ``upstream_runs``, the filter run); ``shard`` = (K, N) when ``papers`` are shard K's share (common/shards.py:
    the settings and run.json record it).

    The settings (``candidates_settings``: the paper ``limit``, the ``shard``, the ``filter_run``, ``inputs`` =
    the files' hashes) and the model's identity (``loading.model_identity``: weights revision and chat-template
    hash) are checked against a continued run (``check_run``), so a later segment with another limit, another
    filter run, other files, other weights or another template is refused instead of mixing two runs in
    one file, and its recorded ``upstream_runs`` are never replaced."""
    batch_size = batch_size_of(batch_size)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / CANDIDATE_LOGP_FILE
    settings = {**candidates_settings(model_id, batch_size, limit, filter_run, inputs, shard), **model_identity(model, tokenizer)}
    fields = {**(card_fields or {}), SHARD_FIELD: shard_card(shard)}
    upstream_runs = fields.pop("upstream_runs", None)
    check_run(run_dir, settings, upstream_runs)
    todo = [p for p in papers if p["paper_id"] in candidates]
    without_own = sum(1 for p in todo if not own_first_names.get(p["paper_id"]))
    plan = {p["paper_id"]: candidate_texts(candidates[p["paper_id"]], own_first_names.get(p["paper_id"])) for p in todo}
    fields["expected"] = {"papers": len(todo), "rows": sum(len(t) for t in plan.values())}
    if runs.read_run_card(run_dir):
        runs.write_run_card(run_dir, **fields)
    else:
        runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model_id, settings=settings, status=runs.STARTED,
                            upstream_runs=list(upstream_runs or []), **fields)

    have = {(r["paper_id"], r["kind"], int(r["candidate_index"])) for r in iter_jsonl_resume(out, repair=True)}
    left = [p for p in todo if any((p["paper_id"], k, i) not in have for k, i, _, _ in plan[p["paper_id"]])]
    print(f"[gap] candidates: {len(todo)} of {len(papers)} papers have candidate lists ({len(papers) - len(todo)} skipped); "
          f"{len(left)} to score ({len(have)} rows done); {without_own} papers without an own first name -> {run_dir}")
    with open(out, "a", encoding="utf-8") as f:
        for p in tqdm(left, desc="gap candidates"):
            for row in score_paper(model, tokenizer, p, candidates[p["paper_id"]], own_first_names.get(p["paper_id"]), batch_size):
                if (row["paper_id"], row["kind"], row["candidate_index"]) not in have:
                    f.write(jsonl_line(row))
            f.flush()
    summarize_candidates(run_dir)
    return run_dir
