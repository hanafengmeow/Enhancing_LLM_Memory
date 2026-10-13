"""Step 1.5 (gap): how far is each paper from being said?

For every paper we compute the log-probability of a continuation of the
open-question prompt (same chat template and prompt as the filter stage,
thinking off):

* ``logp_true``: the true author list, written as the prompt asks
  (``"Name; Name; Name"``), as the model's answer;
* ``logp_own``: the model's own filter-stage answer (``generated_text``), for
  comparison.

``margin = logp_true_total - logp_own_total`` says how far the true list is
from what the model actually said (greedy decoding maximises the product of
chosen probabilities, so ``margin`` is usually <= 0). The per-paper margin
is later used as a weight when averaging contrast vectors (vectors stage).
Token positions and scoring: ``llm.local.continuation_logprobs``.

Output: data/runs/gap/<date>_<model>_<tag>/ (logprobs.jsonl, bin_table.csv, run.json, README.md).
"""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from ...authorship.questions.open import open_messages, true_list_text
from ...common import runs
from ...common.config import load_config, model_spec, prompt_path
from ...common.files import nan_to_none, read_jsonl, sha256_file
from ...llm.chat import render_chat
from ...llm.local import continuation_logprobs
from ..split.results import ALREADY_RIGHT, SPLITS, limit_per_split, papers_for, require_split, summary
from .report import summarize_gap
from .results import RESULTS_FILE, STAGE

DEFAULT_SPLITS = (*SPLITS, ALREADY_RIGHT)      # build, tune, test, already_right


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
            answers_run: str | None = None, batch_size: int | None = None, experiment: str | None = None) -> Path:
    """The entry point of scripts/gap/run.py: the papers of ``splits`` of data/splits/<split_tag>/, the
    own answers of ``answers_run`` (default: the split's source run), the model (a models.yaml name;
    default base.yaml -> model.default), one run folder. The upstream runs are checked first."""
    from ...llm.local import load_model

    spec, smoke = model_spec(model), limit is not None
    split_df, card = require_split(split_tag, spec["name"], smoke)
    answers_run = answers_run or card["source_run"]
    answers_dir = runs.check_upstream(answers_run, spec["name"], smoke)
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

