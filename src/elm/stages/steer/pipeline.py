"""Step 3 (steer; plan v3 steps 5-8): every setting of a grid applied while the model answers the open
question, measured by one of three modes, the baseline (no push) run in the same job.

  score       the fast score (score.py): per paper and setting, the per-name log p of the 20 candidate
              lists, each true author alone and the model's own first name; settings of one layer and
              position share one push (a vector per row) and the prompt's cache
  first_name  the first name generated (generate.py): several papers per batch at one setting
  answers     full greedy answers with the metric panel (generate.py)

The settings come from the experiment's grid (settings.py) or from an earlier run (``from_run``: the
settings it kept, kept_settings.json; or with ``grid.top_cells`` every eligible setting of its best cells,
from its selection table); the vectors from the vectors runs by kind (settings.Directions); the
papers from the split's parts and groups with limits (their label-run group travels with them: the
summary selects on the target papers only). Score rows go to shards (shards.py: scores/<layer and
position>.jsonl plus scores/index.json); the generate modes to one file. Resumable: a (paper, setting)
already written is not run again (a torn last line is dropped and redone). At the end report.py writes
summary_<mode>.csv (targets), summary_<mode>_by_group.csv, summary_<mode>_sign.csv, kept_settings.json,
run.json and README.md. Output: data/runs/steer/<date>_<model>_<tag>/.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from ...authorship.papers import load_candidate_papers
from ...authorship.questions.open import open_messages
from ...common import runs
from ...common.config import ConfigError, load_config, model_spec
from ...common.files import nan_to_none, read_jsonl_resume, sha256_file, spaced_indexes
from ...llm.chat import render_chat
from ..label.results import TARGET, load_open_rows
from ..prepare.results import load_candidates
from ..split.results import TUNE, require_split, split_file
from .generate import answer_rows, first_name_rows, rerun_budget
from .keep import TOP, keep_settings
from .report import summarize
from .results import (ANSWERS, BASELINE, FIRST_NAME, GRID_FILE, MODES, ROW_FILES, SCORE, STAGE, load_kept_settings,
                      load_summary)
from .score import score_paper
from .settings import Directions, Setting, baseline_dict, expand_grid, load_directions
from .shards import ScoreStore

OWN_FIRST_NAME = "own_first_name"      # the filter run's column with the model's own first name


def select_papers(split_df: pd.DataFrame, parts, groups, limit: int | None = None) -> list[dict]:
    """The papers of some parts and groups of a split from a label run, with ``part`` and ``group``.
    ``groups``: a list of group names, or ``{group: limit}`` (that many papers per group, evenly spaced
    through the group's papers in split order; null = all); ``limit`` (a smoke test) caps every group."""
    limits = dict(groups) if isinstance(groups, dict) else {g: None for g in groups}
    rows = split_df[(split_df["part"].isin(list(parts))) & (split_df["group"].isin(list(limits)))]
    chosen: dict[str, dict] = {}
    for (part, group), g in rows.groupby(["part", "group"], sort=False):
        ids = g["paper_id"].tolist()
        n = min(x for x in (limits[group], limit, len(ids)) if x is not None)
        if n <= 0:
            continue
        for i in spaced_indexes(len(ids), n):
            chosen[ids[i]] = {"part": part, "group": group}
    return [{**p, **chosen[p["paper_id"]]} for p in load_candidate_papers() if p["paper_id"] in chosen]


def own_first_names(filter_run: str | Path | None) -> dict[str, str]:
    """``{paper_id: the model's own first name}`` of a filter run (empty without the run or the column)."""
    if not filter_run:
        return {}
    df = load_open_rows(filter_run)
    if df.empty or OWN_FIRST_NAME not in df.columns:
        return {}
    return {pid: name for pid, name in zip(df["paper_id"], df[OWN_FIRST_NAME]) if isinstance(name, str) and name}


def base_settings(from_run: str | Path | None, model: str | None, smoke: bool, top_cells: int | None = None) -> list[Setting] | None:
    """The settings of the run this one continues (checked: exists, complete, same model), or None: the
    settings it kept (kept_settings.json), or with ``top_cells`` every eligible setting of its ``top_cells``
    best cells, the ``top`` keep rule re-applied to its selection table on its keep metric (cells ranked by
    their best z within the cell, no bar, no cap on settings: the first-name run of screen B)."""
    if not from_run:
        return None
    run_dir = runs.check_upstream(from_run, model, smoke)
    kept = load_kept_settings(run_dir)
    if top_cells:
        rule = {"rule": TOP, "metric": kept["metric"], "top_cells": int(top_cells), "top_settings": None,
                "beats_all_controls": False, "require_above_bar": False}
        kept = keep_settings(load_summary(run_dir, kept["mode"]), rule, kept["mode"])
    return [Setting.from_dict(s) for s in kept["settings"]]


def _append(file: Path, rows: list[dict]) -> None:
    with open(file, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(nan_to_none(r), ensure_ascii=False) + "\n")


def run_settings(model, tokenizer, run_dir: Path, mode: str, papers: list[dict], settings: list[Setting],
                 directions: Directions | None, batch_size: int, max_new_tokens: int | None = None,
                 candidates: dict[str, dict] | None = None, own_names: dict[str, str] | None = None,
                 rerun_cut_off: int | None = None) -> int:
    """Run every (paper, setting) not yet written and append the rows (score mode: the shards of
    scores/, then their index; the other modes: the mode's rows file). ``rerun_cut_off`` (answers mode):
    the papers cut at max_new_tokens are generated again with that budget (generate.answer_rows).
    Returns the rows written."""
    prompts = {p["paper_id"]: render_chat(tokenizer, open_messages(p["title"], p["year"])) for p in papers}
    n = 0
    if mode == SCORE:
        store = ScoreStore(run_dir, settings)
        done = store.done()
        cands = candidates or {}
        for p in tqdm(papers, desc="score"):
            pid = p["paper_id"]
            if pid not in cands:
                continue
            todo = [s for s in settings if (pid, s.setting_id) not in done]
            with_base = (pid, BASELINE) not in done
            if not todo and not with_base:
                continue
            rows = score_paper(model, tokenizer, prompts[pid], pid, cands[pid], (own_names or {}).get(pid), todo,
                               directions, batch_size, with_baseline=with_base)
            store.append(rows)
            n += len(rows)
        store.write_index()
        return n
    out = run_dir / ROW_FILES[mode]
    done = {(r["paper_id"], r["setting_id"]) for r in read_jsonl_resume(out)}
    for s in tqdm([None, *settings], desc=mode):
        sid = s.setting_id if s else BASELINE
        todo = [p for p in papers if (p["paper_id"], sid) not in done]
        if not todo:
            continue
        args = (model, tokenizer, todo, [prompts[p["paper_id"]] for p in todo], s, directions, max_new_tokens, batch_size)
        rows = answer_rows(*args, rerun_cut_off=rerun_cut_off) if mode == ANSWERS else first_name_rows(*args)
        _append(out, rows)
        n += len(rows)
    return n


def run_steer(mode: str, vectors_runs: list[str] | None, model: str | None = None, tag: str | None = None,
              run_dir: str | None = None, split_tag: str = "v2", papers: dict | None = None, grid: dict | None = None,
              keep: dict | None = None, from_run: str | None = None, filter_run: str | None = None,
              limit: int | None = None, experiment: str | None = None) -> Path:
    """The entry point of scripts/steer/run.py. ``papers``: ``{parts: [...], groups: [...] or {group: limit}}``
    (default: the tune part, every group); ``grid``: the experiment's grid (settings.expand_grid; with
    ``from_run``, ``grid.top_cells`` takes the best cells of that run instead of its kept settings,
    ``base_settings``); ``keep``: the keep rule of report.py; ``from_run``: the steer run this run continues;
    ``filter_run``: the filter run with the model's own first names (score mode). The upstream runs are
    checked before the model is loaded."""
    from ...llm.loading import model_identity
    from ...llm.local import load_model

    if mode not in MODES:
        raise ConfigError(f"mode must be one of {MODES}, got {mode!r}")
    cfg = load_config()
    scfg, grid, papers = cfg["steer"], dict(grid or {}), dict(papers or {})
    spec, smoke = model_spec(model), limit is not None
    split_df, card = require_split(split_tag, spec["name"], smoke)
    if "part" not in split_df.columns:
        raise runs.UpstreamError(f"split {split_tag!r} is not a split from a label run (no part column)")
    try:
        rerun = rerun_budget(grid.get("rerun_cut_off")) if mode == ANSWERS else None
    except ValueError as e:
        raise ConfigError(str(e)) from None
    directions = load_directions(list(vectors_runs or []), spec["name"], smoke, scfg.get("alpha_reference"))
    base = base_settings(from_run, spec["name"], smoke, grid.get("top_cells"))
    settings = expand_grid(grid, directions.n_layers, directions.relative_norm, base, scfg)
    chosen = select_papers(split_df, papers.get("parts") or [TUNE], papers.get("groups") or sorted(split_df["group"].unique()), limit)
    if not chosen:
        raise ConfigError(f"no paper in parts {papers.get('parts')} and groups {papers.get('groups')} of split {split_tag!r}")
    if not any(p["group"] == TARGET for p in chosen):
        print(f"[steer] WARNING: no target paper among the {len(chosen)} chosen: the summary (effects on targets) will be empty")
    candidates = load_candidates() if mode == SCORE else None
    if mode == SCORE and not candidates:
        raise runs.UpstreamError("data/prepared/candidates.jsonl is empty: build the team items first")
    own = own_first_names(runs.check_upstream(filter_run, spec["name"], smoke) if filter_run else None)
    print(f"[steer] mode {mode}: {len(settings)} settings ({sum(not s.is_control for s in settings)} real) x {len(chosen)} papers "
          f"-> {len(settings) * len(chosen)} measurements, plus the baseline")

    hf_id = spec["hf_id"]
    print(f"loading {hf_id} ...")
    m, tokenizer = load_model(hf_id)
    if int(m.config.num_hidden_layers) != directions.n_layers:
        raise runs.UpstreamError(f"the vectors have {directions.n_layers} layers, the model {m.config.num_hidden_layers}")
    run_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, spec["name"], tag or (f"smoke{limit}_{mode}" if limit else mode))
    run_dir.mkdir(parents=True, exist_ok=True)
    settings_card = {"step": STAGE, "mode": mode, "model": hf_id, **model_identity(m, tokenizer), "split_tag": split_tag, "vectors_runs": list(vectors_runs or []),
                     "from_run": from_run, "filter_run": filter_run, "grid": grid, "papers": papers, "limit": limit,
                     "keep": keep, "split_sha256": sha256_file(split_file(split_tag))}
    runs.check_settings(run_dir, settings_card)
    if not runs.read_run_card(run_dir):
        upstream = [*directions.runs_used.values(), *([from_run] if from_run else []), *([filter_run] if filter_run else [])]
        runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=hf_id, settings=settings_card, status="started",
                            upstream_runs=upstream, split_name=split_tag, **runs.experiment_entry(experiment))
    (run_dir / GRID_FILE).write_text(json.dumps([baseline_dict(), *[s.to_dict() for s in settings]], indent=1), encoding="utf-8")

    max_new = int(scfg["max_new_tokens_first_name"]) if mode == FIRST_NAME else int(cfg["model"]["max_new_tokens"])
    n = run_settings(m, tokenizer, run_dir, mode, chosen, settings, directions, int(grid.get("batch_size") or scfg["batch_size"]),
                     max_new, candidates, own, rerun)
    summarize(run_dir, mode, keep if keep is not None else scfg.get("keep"), {p["paper_id"]: p["group"] for p in chosen})
    print(f"done ({n} new rows) -> {run_dir}")
    return run_dir
