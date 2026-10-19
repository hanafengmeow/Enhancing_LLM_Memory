"""Step 3 (steer; plan v3 steps 5-8): every setting of a grid applied while the model answers the open
question, measured by one of three modes, the baseline (no push) run in the same job.

  score       the fast score (score.py): per paper and setting, the per-name log p of the 20 candidate
              lists, each true author alone and the model's own first name; settings of one layer and
              position share one push (a vector per row) and the prompt's cache
  first_name  the first name generated (generate.py): several papers per batch at one setting
  answers     full greedy answers with the metric panel (generate.py)

Before the model is loaded (a refused run costs no model load; audit INF-I11): the experiment file's keys and
the grid's, keep's and papers' (common/config.check_keys; base.yaml -> steer too); the mode and its keep metric;
the split; the vectors runs and the run continued (``from_run``), which must come from the same split, the
continued run from the same vectors runs (data.md: upstream runs agree); every setting's stored vector; the
papers; the test guard (plan v3 section 7, confirm once on test: a run on the test part needs the filled
pre-registration, exactly its one setting, and no other complete test run of the split); the run folder
(finished, other settings, other code, another process writing it: common/runs.check_settings; the model
identity once the model is loaded).

The settings come from the experiment's grid (settings.py) or from an earlier run (``from_run``: the
settings it kept, kept_settings.json; or with ``grid.top_cells`` every eligible setting of its best cells,
from its selection table); the vectors from the vectors runs by kind (settings.Directions); the
papers from the split's parts and groups with limits (split/results.papers_of; their label-run group travels
with them: the summary selects on the known papers only). Score rows go to shards (shards.py:
scores/<layer and position>.jsonl plus scores/index.json); the generate modes to one file. Resumable: a
(paper, setting) already written is not run again (a torn last line is dropped and redone). At the end
report.py writes the summaries, kept_settings.json, run.json and README.md. Output:
data/runs/steer/<date>_<model>_<tag>/.
"""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from ...authorship.questions.open import open_messages
from ...common import runs, upstream
from ...common.config import ConfigError, check_experiment as check_experiment_file, check_keys, load_config, model_spec
from ...common.files import jsonl_line, sha256_file
from ...common.shards import SHARD_FIELD, plain_name, shard_card, shard_of_name, shard_tag, take_shard
from ...llm.chat import render_chat
from ..evaluate.results import load_prereg
from ..filter.results import is_measure_run, load_own_first_names
from ..label.results import KNOWN, with_new_group_settings
from ..prepare.results import load_candidates
from ..split.results import TEST, TUNE, papers_of, require_split, split_file
from .generate import answer_rows, first_name_rows, rerun_budget, run_order
from .keep import TOP, check_keep, keep_rule, keep_settings
from .generate import written_pairs
from .report import finish
from .results import (ANSWERS, BASELINE, FIRST_NAME, GRID_FILE, MODES, ROW_FILES, SCORE, STAGE, load_kept_settings,
                      load_summary, load_vectors_runs)
from .score import score_paper
from .settings import Directions, Setting, baseline_dict, expand_grid, load_directions, merge_grid, steer_defaults
from .shards import ScoreStore

# The keys a steer experiment file may hold (common/config.check_keys; load_experiment checks only the global list).
TOP_KEYS = ("description", "stage", "model", "tag", "split", "vectors_runs", "from_run", "filter_run", "papers", "grid", "prereg")
PAPERS_KEYS = ("parts", "groups", "limit")


def check_experiment(experiment: str | Path | None) -> None:
    """The experiment file (if any) holds only TOP_KEYS (its sections are checked where they are read)."""
    check_experiment_file(experiment, STAGE, {None: TOP_KEYS})


def own_first_names(filter_run: str | Path | None) -> dict[str, str]:
    """``{paper_id: the model's own first name}`` of a filter run (empty without the run or the column)."""
    if not filter_run or not is_measure_run(filter_run):
        return {}
    return {pid: name for pid, name in load_own_first_names(filter_run).items() if isinstance(name, str) and name}


def base_settings(from_dir: str | Path | None, top_cells: int | None = None) -> list[Setting] | None:
    """The settings of the run this one continues (an upstream run already checked), or None: the settings it
    kept (kept_settings.json), or with ``top_cells`` every eligible setting of its ``top_cells`` best cells, the
    ``top`` keep rule re-applied to its selection table on its keep metric (cells ranked by their best z within
    the cell, no bar, no cap on settings: the first-name run of screen B)."""
    if not from_dir:
        return None
    kept = load_kept_settings(from_dir)
    if top_cells:
        rule = {"rule": TOP, "metric": kept["metric"], "top_cells": int(top_cells), "top_settings": None,
                "beats_all_controls": False, "require_above_bar": False}
        kept = keep_settings(load_summary(from_dir, kept["mode"]), rule, kept["mode"])
    return [Setting.from_dict(s) for s in kept["settings"]]


def _refs(names) -> set[str]:
    return {runs.run_ref(runs.resolve_run(n)) for n in names}


def check_chain(split_sha: str, vectors_runs: list[str], from_dir: Path | None) -> None:
    """data.md, audit STE-F4: every vectors run was built from this run's split (split_sha256), and the run
    continued took its papers from the same split and pushed the same vectors runs; else UpstreamError (a setting
    id of another chain would name another vector, its build papers could be this run's tune or test papers)."""
    for ref in vectors_runs:
        if upstream.split_sha256_of(ref) != split_sha:
            raise runs.UpstreamError(f"vectors run {ref} was built from another split than this run's papers (split_sha256 differs)")
    if from_dir is not None:
        if upstream.split_sha256_of(from_dir) != split_sha:
            raise runs.UpstreamError(f"the run continued, {runs.run_ref(from_dir)}, took its papers from another split")
        if _refs(load_vectors_runs(from_dir)) != _refs(vectors_runs):
            raise runs.UpstreamError(f"the run continued, {runs.run_ref(from_dir)}, pushed the vectors runs "
                                     f"{sorted(load_vectors_runs(from_dir))}, this run names {sorted(vectors_runs)}")


def finished_test_runs(split_sha: str, own_run: str | None = None) -> list[str]:
    """The complete steer runs under data/runs/steer/ on the test part of the split with this sha256 (smoke tests,
    ``limit`` set, left out: they come before the test). ``own_run``: the folder name of the run being written or
    merged now; its own shards (``<own_run>.shard<K>of<N>``, common/shards.py) are left out, since the shards of
    one sharded test run are its parts, not a second test."""
    root = runs.runs_root() / STAGE
    out = []
    for card_file in sorted(root.glob(f"*/{runs.RUN_CARD}")) if root.is_dir() else []:
        name = card_file.parent.name
        if own_run and shard_of_name(name) and name == shard_tag(own_run, shard_of_name(name)):
            continue
        card = runs.read_run_card(card_file.parent) or {}
        s = card.get("settings") or {}
        if (card.get("status") == runs.COMPLETE and TEST in (s.get("parts") or []) and s.get("split_sha256") == split_sha
                and s.get("limit") is None):
            out.append(runs.run_ref(card_file.parent))
    return out


def check_test_part(parts, grid: dict, prereg: str | Path | None, split_sha: str, own_run: str | None = None) -> dict | None:
    """Plan v3 section 7 as a refusal (code.md; audit STE-F3): a run on the test part needs the experiment's
    ``prereg`` file filled (evaluate/results.load_prereg: no TODO left, a ``Setting id:`` line), ``grid.settings``
    = exactly that one setting id, and no complete full test run of the same split before it (the test is run
    once; its own smoke test and its own shards, ``own_run``, do not count). Returns the file entry for run.json
    (None off the test part)."""
    if TEST not in parts:
        return None
    if not prereg:
        raise ConfigError("a run on the test part needs the experiment's prereg (docs/discussions/caa/prereg.md): the "
                          "setting and the test rule are fixed there before the test runs")
    entry = load_prereg(prereg, require_setting=True)
    named = list(grid.get("settings") or [])
    if named != [entry["setting_id"]]:
        raise ConfigError(f"the test runs the one setting of {entry['file']} ({entry['setting_id']}); grid.settings names {named}")
    done = finished_test_runs(split_sha, own_run)
    if done:
        raise runs.RunConfigError(f"the test part of this split was already run ({', '.join(done)}): the test is run once "
                                  "(plan v3 section 7); a new test needs a new split")
    return entry


def run_settings(model, tokenizer, run_dir: Path, mode: str, papers: list[dict], settings: list[Setting],
                 directions: Directions | None, batch_size: int, max_new_tokens: int | None = None,
                 candidates: dict[str, dict] | None = None, own_names: dict[str, str] | None = None,
                 rerun_cut_off: int | None = None, done: set | None = None) -> int:
    """Run every (paper, setting) not yet written and append the rows (score mode: the shards of
    scores/, then their index; the other modes: the mode's rows file). ``rerun_cut_off`` (answers mode):
    the papers cut at max_new_tokens are generated again with that budget (generate.answer_rows). ``done``: the
    (paper, setting) pairs already written (``written_pairs``; read here when not given). Returns the rows written."""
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
    done = written_pairs(run_dir, mode) if done is None else done
    for s in tqdm([None, *settings], desc=mode):
        sid = s.setting_id if s else BASELINE
        todo = [p for p in papers if (p["paper_id"], sid) not in done]
        if not todo:
            continue
        args = (model, tokenizer, todo, [prompts[p["paper_id"]] for p in todo], s, directions, max_new_tokens, batch_size)
        rows = answer_rows(*args, rerun_cut_off=rerun_cut_off) if mode == ANSWERS else first_name_rows(*args)
        with open(out, "a", encoding="utf-8") as f:
            f.writelines(jsonl_line(r) for r in rows)
        n += len(rows)
    return n


def run_steer(mode: str | None, vectors_runs: list[str] | None, model: str | None = None, tag: str | None = None,
              run_dir: str | None = None, split_tag: str = "v2", papers: dict | None = None, grid: dict | None = None,
              from_run: str | None = None, filter_run: str | None = None, limit: int | None = None,
              experiment: str | None = None, prereg: str | None = None, layers=None, alphas=None, positions=None,
              shard: tuple[int, int] | None = None, merge_shards: int | None = None,
              accept_code_change: str | None = None) -> Path:
    """The entry point of scripts/steer/run.py. ``mode``: the --mode flag (else the grid's, else base.yaml
    steer.mode); ``papers``: ``{parts: [...], groups: [...] or {group: limit}, limit}`` (default: the tune part,
    every group); ``grid``: the experiment's grid, ``layers`` / ``alphas`` / ``positions`` the flags on top
    (settings.merge_grid; with ``from_run``, ``grid.top_cells`` takes the best cells of that run instead of its
    kept settings, ``base_settings``); ``from_run``: the steer run this run continues; ``filter_run``: the filter
    run with the model's own first names (score mode); ``prereg``: the pre-registration file (the test part);
    ``shard`` = (K, N): papers K, K+N, ... of the chosen papers, every setting, into the shard folder
    ``<tag>.shard<K>of<N>`` (common/shards.py); ``merge_shards`` = N: no model is loaded, the N shard folders of
    this run are merged into ``<date>_<model>_<tag>`` (or ``run_dir``) and summarised on all the papers (merge.py).
    Every check that needs no model comes before the model is loaded. ``accept_code_change``: the user's reason to continue this run across a code change that could change a run's rows in general (--accept-code-change; runs.check_settings records it in run.json)."""
    from ...llm.loading import IDENTITY_KEYS, load_model, model_identity

    check_experiment(experiment)
    scfg, cfg = steer_defaults(), load_config()
    grid = merge_grid(grid, layers, alphas, positions)
    papers = with_new_group_settings({"papers": dict(check_keys(papers, PAPERS_KEYS, "papers of the steer experiment"))})["papers"]
    mode = mode or grid.get("mode") or scfg["mode"]
    if mode not in MODES:
        raise ConfigError(f"mode must be one of {MODES}, got {mode!r}")
    rule = keep_rule(grid.get("keep"))
    check_keep(rule, mode)
    if mode != ANSWERS and grid.get("rerun_cut_off") is not None:
        raise ConfigError(f"rerun_cut_off re-runs cut-off answers: it belongs to mode {ANSWERS!r}, not {mode!r}")
    rerun = rerun_budget(grid.get("rerun_cut_off", scfg["rerun_cut_off"]), int(cfg["model"]["max_new_tokens"])) if mode == ANSWERS else None
    spec, smoke = model_spec(model), limit is not None
    plain_tag = tag or (f"smoke{limit}_{mode}" if limit else mode)           # the run's folder: the shard suffix on top
    run_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, spec["name"], shard_tag(plain_tag, None if merge_shards else shard))
    run_dir.mkdir(parents=True, exist_ok=True)
    split_df, _ = require_split(split_tag, spec["name"], smoke)
    split_sha = sha256_file(split_file(split_tag))
    parts = list(papers.get("parts") or [TUNE])
    prereg_entry = check_test_part(parts, grid, prereg, split_sha, plain_name(run_dir.name))
    vectors_runs = list(vectors_runs or [])
    directions = load_directions(vectors_runs, spec["name"], smoke, scfg["alpha_reference"])
    from_dir = upstream.check_upstream(from_run, spec["name"], smoke) if from_run else None
    check_chain(split_sha, vectors_runs, from_dir)
    settings = run_order(expand_grid(grid, directions.n_layers, directions.relative_norm, base_settings(from_dir, grid.get("top_cells")), scfg),
                         grid.get("order", scfg["order"]), grid.get("first_layers", scfg["first_layers"]))
    if not settings:
        raise ConfigError("the grid holds no setting to push")
    missing = directions.missing(settings)
    if missing:
        raise runs.UpstreamError(f"the vectors runs {sorted(directions.runs_used.values())} hold no stored vector for {len(missing)} "
                                 f"settings, e.g. {missing[:3]} (n_shuffled_controls above a run's n_shuffled, or a method or "
                                 "aggregation it did not build)")
    all_chosen = papers_of(split_df, parts, papers.get("groups") or sorted(split_df["group"].unique()), limit)
    if not all_chosen:
        raise ConfigError(f"no paper in parts {parts} and groups {papers.get('groups')} of split {split_tag!r}")
    chosen = take_shard(all_chosen, shard)
    if not any(p["group"] == KNOWN for p in chosen):
        print(f"[steer] WARNING: no known paper among the {len(chosen)} chosen: the summary (effects on known papers) will be empty")
    candidates = load_candidates() if mode == SCORE else None
    if mode == SCORE and not candidates:
        raise runs.UpstreamError("data/prepared/candidates.jsonl is empty: build the team items first")
    if merge_shards is not None:
        from .merge import merge_steer
        merge_steer(run_dir, int(merge_shards), mode, rule, all_chosen, candidates)
        print(f"done -> {run_dir}")
        return run_dir
    own = own_first_names(upstream.check_upstream(filter_run, spec["name"], smoke) if filter_run else None)

    hf_id = spec["hf_id"]
    settings_card = {"step": STAGE, "mode": mode, "model": hf_id, "split_tag": split_tag, "vectors_runs": vectors_runs,
                     "from_run": from_run, "filter_run": filter_run, "grid": grid, "papers": papers, "parts": parts, "limit": limit,
                     SHARD_FIELD: shard_card(shard), "keep": rule, "defaults": scfg, "split_sha256": split_sha, "prereg": prereg_entry}
    if runs.is_finished(run_dir):                 # the same run again (a sharded run submitted again): nothing to do
        diff = runs.settings_diff(with_new_group_settings((runs.read_run_card(run_dir) or {}).get("settings") or {}),
                                  settings_card, IDENTITY_KEYS)
        if diff:
            raise runs.RunConfigError(f"{runs.run_ref(run_dir)} is a complete run with other settings "
                                      f"({', '.join(diff)}): a finished run is never rewritten; use a new --tag.")
        print(f"[steer] {runs.run_ref(run_dir)} is already complete: nothing to do, not rewritten")
        return run_dir
    runs.check_settings(run_dir, settings_card, ignore=IDENTITY_KEYS, accept_code_change=accept_code_change,
                        recorded_as=with_new_group_settings)   # the identity: once loaded; old group names read as today's
    where = f"shard {shard[0]} of {shard[1]}: " if shard else ""
    print(f"[steer] mode {mode}: {where}{len(settings)} settings ({sum(not s.is_control for s in settings)} real) x {len(chosen)} papers "
          f"-> {len(settings) * len(chosen)} measurements, plus the baseline")
    groups, sizes = {p["paper_id"]: p["group"] for p in chosen}, {p["paper_id"]: len(p["authors"]) for p in chosen}
    done = written_pairs(run_dir, mode) if mode != SCORE and runs.read_run_card(run_dir) else None   # a chain's later task
    if done is not None and len(done) >= (len(settings) + 1) * len(chosen):                     # nothing left for the model
        print(f"[steer] every (paper, setting) of {runs.run_ref(run_dir)} is written: no model is loaded")
        return finish(run_dir, mode, rule, groups, sizes, shard)

    print(f"loading {hf_id} ...")
    m, tokenizer = load_model(hf_id)
    if int(m.config.num_hidden_layers) != directions.n_layers:
        raise runs.UpstreamError(f"the vectors have {directions.n_layers} layers, the model {m.config.num_hidden_layers}")
    settings_card = {**settings_card, **model_identity(m, tokenizer)}
    runs.check_settings(run_dir, settings_card, recorded_as=with_new_group_settings)
    if not runs.read_run_card(run_dir):
        upstream_refs = [*directions.runs_used.values(), *([from_run] if from_run else []), *([filter_run] if filter_run else [])]
        runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=hf_id, settings=settings_card, status=runs.STARTED,
                            upstream_runs=upstream_refs, split_name=split_tag, **runs.experiment_entry(experiment),
                            **{SHARD_FIELD: shard_card(shard)})
    (run_dir / GRID_FILE).write_text(json.dumps([baseline_dict(), *[s.to_dict() for s in settings]], indent=1), encoding="utf-8")

    max_new = int(scfg["max_new_tokens_first_name"]) if mode == FIRST_NAME else int(cfg["model"]["max_new_tokens"])
    n = run_settings(m, tokenizer, run_dir, mode, chosen, settings, directions, int(grid.get("batch_size", scfg["batch_size"])),
                     max_new, candidates, own, rerun, done=done)
    print(f"done ({n} new rows) -> {run_dir}")
    return finish(run_dir, mode, rule, groups, sizes, shard)
