"""The candidates path of the gap stage (plan v3 step 1.5; GPU): for every paper, the unsteered log p of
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
"""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from ...authorship.names import FORMAT, LIST_CAP, first_name_text, format_list, scored_names
from ...authorship.questions.open import PROMPT_FILE, open_messages
from ...common import runs
from ...common.config import load_config, prompt_path
from ...common.files import nan_to_none, read_jsonl_resume, sha256_file
from ...llm.chat import render_chat
from ...llm.loading import model_identity
from ...llm.scoring import candidate_logprobs
from .results import AUTHOR_FIRST_KIND, CANDIDATE_LOGP_FILE, CANDIDATES_MODE, LIST_KIND, OWN_FIRST_CANDIDATE, STAGE, TRUE_CANDIDATE


def candidate_texts(row: dict, own_first_name: str | None) -> list[tuple[str, int, str, int]]:
    """``(kind, candidate_index, text, n_scored)`` of every candidate of one paper: the lists in stored
    order (the shared format, at most LIST_CAP names then "et al."; ``n_scored`` = the names that get a
    span, ``names.scored_names``), the model's own first name (index -1) when it wrote one, then each
    true author alone (kind ``author_first``, index = its position); the single names end with ";" when
    the true list has more than one name (``names.first_name_text``, which also caps a name's words)."""
    lists = row["lists"]
    true = lists[TRUE_CANDIDATE]
    out = [(LIST_KIND, i, format_list(names), len(scored_names(names))) for i, names in enumerate(lists)]
    if own_first_name:
        out.append((LIST_KIND, OWN_FIRST_CANDIDATE, first_name_text(own_first_name, true), 1))
    out += [(AUTHOR_FIRST_KIND, j, first_name_text(format_list(names), true), 1)
            for j, names in enumerate(row.get("author_first") or [])]
    return out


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
                     own_first_names: dict[str, str | None], batch_size: int | None = None, resume: bool = True,
                     model_id: str = "", card_fields: dict | None = None, limit: int | None = None,
                     filter_run: str | None = None) -> Path:
    """Score the candidates of every paper that has a row in ``candidates`` (``{paper_id: row}`` of
    candidates.jsonl), appending the rows to ``candidate_logp.jsonl`` after each paper (a paper with any
    row missing is scored again and only its missing rows are written), then write bin_table.csv,
    run.json and README.md (report.summarize_candidates). ``card_fields`` go into run.json.

    The settings hold the paper ``limit`` and the ``filter_run`` (the reference of the run whose own first
    names are scored) next to the model's identity (``loading.model_identity``: weights revision and
    chat-template hash), so a later segment with another limit, another filter run, other weights or
    another template is refused (``runs.check_settings``) instead of mixing two runs in one file. A
    continued run never replaces its recorded ``upstream_runs``: a segment that names other ones is refused."""
    from .report import summarize_candidates

    batch_size = int(batch_size or load_config()["gap"]["batch_size"])
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / CANDIDATE_LOGP_FILE
    settings = {"step": STAGE, "mode": CANDIDATES_MODE, "model": model_id, **model_identity(model, tokenizer),
                "batch_size": batch_size, "format": FORMAT, "list_cap": LIST_CAP, "limit": limit, "filter_run": filter_run,
                "prompt_sha256": sha256_file(prompt_path(PROMPT_FILE))}
    runs.check_settings(run_dir, settings)
    todo = [p for p in papers if p["paper_id"] in candidates]
    without_own = sum(1 for p in todo if not own_first_names.get(p["paper_id"]))
    plan = {p["paper_id"]: candidate_texts(candidates[p["paper_id"]], own_first_names.get(p["paper_id"])) for p in todo}
    expected = {"papers": len(todo), "rows": sum(len(t) for t in plan.values())}
    fields = {**(card_fields or {}), "expected": expected}
    card = runs.read_run_card(run_dir)
    if card:
        given = fields.pop("upstream_runs", None)
        if given is not None and list(given) != list(card.get("upstream_runs") or []):
            raise runs.RunConfigError(
                f"{run_dir} was started with the upstream runs {card.get('upstream_runs')}; this segment names {given}. "
                "A run's upstream runs are never replaced: use a new --tag (a new folder).")
        runs.write_run_card(run_dir, **fields)
    else:
        runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model_id, settings=settings,
                            status="started", **fields)

    done = read_jsonl_resume(out) if resume else []
    have = {(r["paper_id"], r["kind"], int(r["candidate_index"])) for r in done}
    left = [p for p in todo if any((p["paper_id"], k, i) not in have for k, i, _, _ in plan[p["paper_id"]])]
    print(f"[gap] candidates: {len(todo)} of {len(papers)} papers have candidate lists ({len(papers) - len(todo)} skipped); "
          f"{len(left)} to score ({len(done)} rows done); {without_own} papers without an own first name -> {run_dir}")
    with open(out, "a", encoding="utf-8") as f:
        for p in tqdm(left, desc="gap candidates"):
            for row in score_paper(model, tokenizer, p, candidates[p["paper_id"]], own_first_names.get(p["paper_id"]), batch_size):
                if (row["paper_id"], row["kind"], row["candidate_index"]) in have:
                    continue
                f.write(json.dumps(nan_to_none(row), ensure_ascii=False) + "\n")
            f.flush()
    summarize_candidates(run_dir)
    return run_dir
