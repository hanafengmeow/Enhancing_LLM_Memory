"""The candidates path of the gap stage (plan v3 step 1.5; GPU): for every paper, the unsteered log p of
each candidate list of data/prepared/candidates.jsonl written as the answer to the open question
(teacher forcing; the prompt's key/value cache is built once and shared by the candidates): the true
list, the real teams of up to 19 other papers, each true author alone as the first name, and the first
name the model itself wrote in the filter run. Per token and per name (the ";" after a name belongs to
that name); one JSON line per candidate, appended paper by paper; a stopped run continues where it was
(a torn last line is dropped and redone). Needs no split: the margins of plan v3 section 5 are computed
by the label stage from these rows, so a changed margin rule never needs a new GPU run.
"""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from ...authorship.names import FORMAT, LIST_CAP, format_list
from ...authorship.questions.open import PROMPT_FILE, open_messages
from ...common import runs
from ...common.config import load_config, prompt_path
from ...common.files import nan_to_none, read_jsonl_resume, sha256_file
from ...llm.chat import render_chat
from ...llm.scoring import NAME_SEPARATOR, candidate_logprobs
from .results import AUTHOR_FIRST_KIND, CANDIDATE_LOGP_FILE, CANDIDATES_MODE, LIST_KIND, OWN_FIRST_CANDIDATE, STAGE, TRUE_CANDIDATE


def first_name_text(name: str, true_list: list[str]) -> str:
    """A single name written as the first name of a list of the true list's length: followed by ";" when
    the true list has more than one name, so its tokens are exactly the first name's tokens of such a
    list (the true first author alone then scores the same as position 1 of the true list)."""
    return name + NAME_SEPARATOR if len(true_list) > 1 else name


def candidate_texts(row: dict, own_first_name: str | None) -> list[tuple[str, int, str]]:
    """``(kind, candidate_index, text)`` of every candidate of one paper: the lists in stored order (the
    shared format, at most LIST_CAP names then "et al."), the model's own first name (index -1) when it
    wrote one, then each true author alone (kind ``author_first``, index = its position)."""
    lists = row["lists"]
    true = lists[TRUE_CANDIDATE]
    out = [(LIST_KIND, i, format_list(names)) for i, names in enumerate(lists)]
    if own_first_name:
        out.append((LIST_KIND, OWN_FIRST_CANDIDATE, first_name_text(own_first_name, true)))
    out += [(AUTHOR_FIRST_KIND, j, first_name_text(format_list(names), true))
            for j, names in enumerate(row.get("author_first") or [])]
    return out


def candidate_row(paper_id: str, kind: str, index: int, text: str, score) -> dict:
    """One line of candidate_logp.jsonl (CANDIDATE_KEYS) from a ``llm.scoring.CandidateScore``: the
    tokens, their log p, the token span of each name (the ";" with the name before it; a final ";" alone
    forms no name) and the per-name sums."""
    spans = [list(s) for s in score.names]
    if spans and spans[-1][0] == spans[-1][1]:
        spans = spans[:-1]
    return {"paper_id": paper_id, "kind": kind, "candidate_index": index, "text": text, "n_names": len(spans),
            "token_ids": list(score.token_ids), "per_token_logp": list(score.token_logp), "token_offsets": spans,
            "per_name_logp": [float(sum(score.token_logp[a:b])) for a, b in spans], "fallback_join": int(score.fallback)}


def score_paper(model, tokenizer, paper: dict, cand_row: dict, own_first_name: str | None,
                batch_size: int) -> list[dict]:
    """Every candidate of one paper scored under its open-question prompt (one cached prompt pass)."""
    prompt = render_chat(tokenizer, open_messages(paper["title"], paper["year"]))
    texts = candidate_texts(cand_row, own_first_name)
    scores = candidate_logprobs(model, tokenizer, prompt, [t for _, _, t in texts], batch_size=batch_size)
    return [candidate_row(paper["paper_id"], kind, index, text, s) for (kind, index, text), s in zip(texts, scores)]


def score_candidates(model, tokenizer, run_dir: str | Path, papers: list[dict], candidates: dict[str, dict],
                     own_first_names: dict[str, str | None], batch_size: int | None = None, resume: bool = True,
                     model_id: str = "", card_fields: dict | None = None) -> Path:
    """Score the candidates of every paper that has a row in ``candidates`` (``{paper_id: row}`` of
    candidates.jsonl), appending the rows to ``candidate_logp.jsonl`` after each paper (a paper with any
    row missing is scored again and only its missing rows are written), then write bin_table.csv,
    run.json and README.md (report.summarize_candidates). ``card_fields`` go into run.json."""
    from .report import summarize_candidates

    batch_size = int(batch_size or load_config()["gap"]["batch_size"])
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / CANDIDATE_LOGP_FILE
    settings = {"step": STAGE, "mode": CANDIDATES_MODE, "model": model_id, "batch_size": batch_size,
                "format": FORMAT, "list_cap": LIST_CAP, "prompt_sha256": sha256_file(prompt_path(PROMPT_FILE))}
    runs.check_settings(run_dir, settings)
    todo = [p for p in papers if p["paper_id"] in candidates]
    without_own = sum(1 for p in todo if not own_first_names.get(p["paper_id"]))
    plan = {p["paper_id"]: candidate_texts(candidates[p["paper_id"]], own_first_names.get(p["paper_id"])) for p in todo}
    expected = {"papers": len(todo), "rows": sum(len(t) for t in plan.values())}
    fields = {**(card_fields or {}), "expected": expected}
    if runs.read_run_card(run_dir):
        runs.write_run_card(run_dir, **fields)
    else:
        runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model_id, settings=settings,
                            status="started", **fields)

    done = read_jsonl_resume(out) if resume else []
    have = {(r["paper_id"], r["kind"], int(r["candidate_index"])) for r in done}
    left = [p for p in todo if any((p["paper_id"], k, i) not in have for k, i, _ in plan[p["paper_id"]])]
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
