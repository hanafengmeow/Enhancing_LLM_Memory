"""Step 1.5 (gap): how far is each paper from being said? Two paths.

The candidates path (plan v3; ``run_candidates``, chosen by ``run_gap`` when a ``filter_run`` is named):
for every paper of data/prepared/candidates.jsonl, the unsteered log p of the true list, of 19 real
teams of other papers, of each true author alone and of the model's own first name (from the filter
run), written as answers to the open question (candidates.py). No split is needed; the label stage
computes the margins. Output: data/runs/gap/<date>_<model>_<tag>/ (candidate_logp.jsonl, bin_table.csv,
run.json, README.md).

The old path (``score_papers``; used when no filter run is named): for every paper of a split, the
log p of the true author list (``"Name; Name; Name"``) and of the model's own filter-stage answer
(``generated_text``) as continuations of the open-question prompt; ``margin = logp_true_total -
logp_own_total`` (greedy decoding maximises the product of chosen probabilities, so it is usually <= 0),
the weight of the ``wmean`` vectors. Output: logprobs.jsonl, bin_table.csv, run.json, README.md.
"""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from ...authorship.papers import load_candidate_papers
from ...authorship.questions.open import open_messages, true_list_text
from ...common import runs, upstream
from ...common.config import ConfigError, load_config, model_spec, prompt_path
from ...common.files import nan_to_none, read_jsonl, sha256_file
from ...llm.chat import render_chat
from ...llm.scoring import continuation_logprobs
from ..filter.results import load_own_first_names
from ..prepare.results import load_candidates
from ..split.results import ALREADY_RIGHT, SPLITS, limit_per_split, papers_for, require_split, summary
from .candidates import score_candidates
from .report import summarize_gap
from .results import RESULTS_FILE, STAGE

DEFAULT_SPLITS = (*SPLITS, ALREADY_RIGHT)      # build, tune, test, already_right (the old path)


# ── the candidates path (plan v3) ────────────────────────────────────────────

def run_candidates(model: str | None = None, tag: str | None = None, run_dir: str | None = None,
                   filter_run: str | None = None, limit: int | None = None, batch_size: int | None = None,
                   experiment: str | None = None) -> Path:
    """Every paper of data/prepared/candidates.jsonl (``limit``: N papers evenly spaced through the
    list), the own first names of ``filter_run`` (a measure run of the filter stage, checked first:
    exists, complete, same model; a smoke test only warns), the model (a models.yaml name), one run
    folder. Returns the run folder."""
    from ...llm.loading import load_model

    if not filter_run:
        raise ConfigError("the candidates path needs the filter run whose open answers give the model's own first "
                          "name: --filter-run filter/<run id> (or filter_run: in the experiment file)")
    spec, smoke = model_spec(model), limit is not None
    filter_dir = upstream.check_upstream(filter_run, spec["name"], smoke)
    own = load_own_first_names(filter_dir)
    candidates = load_candidates()
    if not candidates:
        raise ConfigError("data/prepared/candidates.jsonl is not built: scripts/prepare/build_team_items.py")
    papers = load_candidate_papers(limit)

    print(f"loading {spec['hf_id']} ...")
    m, tokenizer = load_model(spec["hf_id"])
    run_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, spec["name"], tag or runs.default_tag(limit))
    filter_ref = runs.run_ref(filter_dir)
    fields = {"upstream_runs": [filter_ref], **runs.experiment_entry(experiment)}
    score_candidates(m, tokenizer, run_dir, papers, candidates, own, batch_size=batch_size, model_id=spec["hf_id"],
                     card_fields=fields, limit=limit, filter_run=filter_ref)
    print(f"done -> {run_dir}")
    return run_dir


# ── the old path: true list vs own answer on a split ─────────────────────────

def score_paper(model, tokenizer, paper: dict, own_text: str | None, batch_size: int = 8) -> dict:
    """logp of the true list and of the model's own answer for one paper."""
    prompt_text = render_chat(tokenizer, open_messages(paper["title"], paper["year"]))
    conts = [true_list_text(paper["authors"])]
    if own_text:
        conts.append(own_text)
    res = continuation_logprobs(model, tokenizer, prompt_text, conts, batch_size)
    rec = {"paper_id": paper["paper_id"], "citation_bin": paper.get("citation_bin"),
           "logp_true_total": res[0][0], "logp_true_mean": res[0][1], "n_tokens_true": res[0][2],
           "logp_own_total": None, "logp_own_mean": None, "n_tokens_own": 0, "margin": None}
    if own_text:
        rec.update(logp_own_total=res[1][0], logp_own_mean=res[1][1], n_tokens_own=res[1][2],
                   margin=res[0][0] - res[1][0])
    return rec


def score_papers(model, tokenizer, run_dir: str | Path, papers: list[dict], own_answers: dict[str, str],
                 batch_size: int | None = None, resume: bool = True, model_id: str = "",
                 card_fields: dict | None = None) -> Path:
    """Score every paper, appending one JSON line each to ``logprobs.jsonl``
    (resumable), then write bin_table.csv, run.json and README.md. ``card_fields``
    go into run.json (upstream runs, split, experiment file)."""
    cfg = load_config()
    batch_size = batch_size or int(cfg["gap"]["batch_size"])
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / RESULTS_FILE
    settings = {"step": STAGE, "model": model_id, "batch_size": batch_size,
                "prompt_sha256": sha256_file(prompt_path("open_question.json"))}
    runs.check_settings(run_dir, settings)
    if not runs.read_run_card(run_dir):
        runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model_id, settings=settings,
                            status="started", **(card_fields or {}))
    elif card_fields:
        runs.write_run_card(run_dir, **card_fields)

    done = {r["paper_id"] for r in read_jsonl(out)} if resume else set()
    todo = [p for p in papers if p["paper_id"] not in done]
    print(f"[gap] {len(papers)} papers, {len(todo)} to do -> {run_dir}")
    with open(out, "a", encoding="utf-8") as f:
        for p in tqdm(todo, desc="gap logprob"):
            rec = score_paper(model, tokenizer, p, own_answers.get(p["paper_id"]), batch_size)
            f.write(json.dumps(nan_to_none(rec), ensure_ascii=False) + "\n")
            f.flush()
    summarize_gap(run_dir)
    return run_dir


def run_gap(model: str | None = None, tag: str | None = None, run_dir: str | None = None,
            split_tag: str = "v1", limit: int | None = None, splits=DEFAULT_SPLITS,
            answers_run: str | None = None, batch_size: int | None = None, experiment: str | None = None,
            filter_run: str | None = None) -> Path:
    """The entry point of scripts/gap/run.py. With ``filter_run`` the candidates path of plan v3 runs
    (``run_candidates``: all papers, no split). Otherwise the old path: the papers of ``splits`` of
    data/splits/<split_tag>/, the own answers of ``answers_run`` (default: the split's source run), the
    model (a models.yaml name; default base.yaml -> model.default), one run folder. The upstream runs
    are checked first."""
    if filter_run:
        return run_candidates(model=model, tag=tag, run_dir=run_dir, filter_run=filter_run, limit=limit,
                              batch_size=batch_size, experiment=experiment)
    from ...llm.loading import load_model

    spec, smoke = model_spec(model), limit is not None
    split_df, card = require_split(split_tag, spec["name"], smoke)
    answers_run = answers_run or card["source_run"]
    answers_dir = upstream.check_upstream(answers_run, spec["name"], smoke)
    print(f"using split {split_tag}:\n{summary(split_df)}")
    papers, answers = papers_for(split_df[split_df["split"].isin(list(splits))], answers_run)
    papers = limit_per_split(papers, limit)

    print(f"loading {spec['hf_id']} ...")
    m, tokenizer = load_model(spec["hf_id"])
    run_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, spec["name"], tag or runs.default_tag(limit))
    fields = {"upstream_runs": [runs.run_ref(answers_dir)], "split_name": split_tag, **runs.experiment_entry(experiment)}
    score_papers(m, tokenizer, run_dir, papers, answers, batch_size=batch_size, model_id=spec["hf_id"],
                 card_fields=fields)
    print(f"done -> {run_dir}")
    return run_dir
