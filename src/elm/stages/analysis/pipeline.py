"""analysis (CPU; a side stage, not a step): the entries of docs/discussions/analysis/README.md computed from one
filter run (a measure run of plan v3) and, for A2, a second filter run to compare with. Output:
data/runs/analysis/<date>_<model>_<tag>/ with one csv per entry (a1.csv, ...), examples.md, README.md and run.json
(the runs read, every input file with its sha256, the skipped entries and why).

Refusals before anything is read (code.md, data.md): the experiment file's keys at every level; base.yaml -> analysis
(every key, no other); an unknown entry id; a filter run that does not exist, is not a measure run, read another
papers file than data/prepared/ holds, or is not complete (unless ``allow_partial``: a first look at a run still
being written; the README then says partial: N papers). Anything an entry needs that is missing (no multiple-choice rows yet,
no noise file, no compare run, a compare run of another model or papers file) skips that entry with a note, never
the run.

E5 (steer_partial.py) is a run of its own: ``steer_runs`` (a list of ``{run, shards}``; or one run as ``steer_run`` and
``grid.shards``, the form before 2026-10-22) names the shard folders of each steer run still being written, and the run
reads only them (no filter run); its refusals: a shard that has not started, is not shard K of N of an answers-mode steer
run, or has other settings or another grid.json than shard 1; a split other than the run's; a baseline not finished in
every shard; runs that do not agree or read the test part (steer_runs.py). Intervals: base.yaml analysis (n_bootstrap, bootstrap_seed, ci_level).

E6 (recall_states/) is a run of its own too, and the one entry that loads the model: the filter run's open answers of
the papers of ``split`` / ``papers`` (parts, groups, limit) that are mixed (a true author and a made-up name), teacher-forced,
their states read at the names, and the probes on the CPU (its own options in ``grid``: recall_states/run.OPTION_KEYS).

E7 (direction_cosines.py) is a filter-run entry like E4, with two more inputs: the per-paper differences of each run of
``vectors_runs`` (vectors/results.load_diffs; a run whose differences the clone does not hold is noted and left out) and
``recall_states_run``, a finished E6 run of the filter run's model holding its states (checked: complete, the model,
entries [E6], e6_hidden.pt here; a problem is noted and that part left out)."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pandas as pd

from ...authorship.papers import load_candidate_papers
from ...common import runs, upstream
from ...common.config import ConfigError, check_experiment as check_experiment_file, check_keys, load_config, runs_dir
from ...common.files import sha256_file
from ..filter.results import (MC_FILE, NOISE_FILE, OPEN_FILE, is_measure_run, load_measure_mc, load_measure_open,
                              load_noise_rows, load_open_answers)
from ..prepare.results import papers_file
from ..vectors.results import STATES_FILE, diffs_file, diffs_source
from . import direction_cosines, mc, open_answers, steer_partial, vector_states
from .inputs import COMPARE, MC, NOISE, OPEN, Inputs, SkipEntry, score_compare, score_open
from .steer_runs import look, open_runs
from .recall_states.measure import HIDDEN_FILE, has_states
from .recall_states.run import OPTION_KEYS as RECALL_OPTIONS, run_recall_states
from .report import write_run, write_steer_partial_run
from .results import ENTRIES, FILTER_ENTRIES, MODEL_ENTRIES, NAMES, STAGE, STEER_ENTRIES, VECTORS_ENTRIES, entry_file

TOP_KEYS = ("description", "stage", "tag", "filter_run", "compare_run", "vectors_runs", "recall_states_run", "steer_run", "steer_runs",
            "split", "papers", "grid")
GRID_KEYS = ("entries", "allow_partial", "shards", "metrics", "pool_layers", *RECALL_OPTIONS)
PAPERS_KEYS = ("parts", "groups", "limit")                 # E6's papers section: which papers of the split
STEER_OPTIONS = ("shards", "metrics", "pool_layers")      # E5's settings (grid.<key>): only with a steer run
SETTING_KEYS = ("n_examples", "top_names", "team_sizes", "n_bootstrap", "bootstrap_seed", "ci_level")   # base.yaml -> analysis (E4, E5 and E7 read the last three)
ENTRY_FUNCTIONS = {**open_answers.ENTRY_FUNCTIONS, **mc.ENTRY_FUNCTIONS, **vector_states.ENTRY_FUNCTIONS, **direction_cosines.ENTRY_FUNCTIONS}


def check_experiment(experiment: str | Path | None) -> None:
    """The experiment file (if any) holds only keys this stage reads: TOP_KEYS at the top level and GRID_KEYS in
    ``grid`` (common.config.check_keys; ConfigError names the unknown keys)."""
    check_experiment_file(experiment, STAGE, {None: TOP_KEYS, "papers": PAPERS_KEYS, "grid": GRID_KEYS})


def analysis_settings() -> dict:
    """base.yaml -> analysis: every key of SETTING_KEYS and no other (ConfigError otherwise); ``team_sizes`` is a
    list of [low, high] integer bins, low <= high, in rising order and disjoint (``check_team_sizes``: a team size in
    two bins would be counted under the first one only)."""
    own = check_keys(load_config().get("analysis"), SETTING_KEYS, "config/base.yaml -> analysis")
    missing = [k for k in SETTING_KEYS if k not in own]
    if missing:
        raise ConfigError(f"config/base.yaml -> analysis lacks {missing}")
    check_team_sizes(own["team_sizes"])
    return dict(own)


def check_team_sizes(sizes) -> None:
    """ConfigError unless ``sizes`` is [[low, high], ...] of integers with low <= high, each bin above the one before
    (so the bins are disjoint and in order; a gap between them is allowed: C1 reports such a team size as OTHER)."""
    where = "config/base.yaml -> analysis.team_sizes"
    if not isinstance(sizes, list) or not sizes or not all(isinstance(b, list) and len(b) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in b) for b in sizes):
        raise ConfigError(f"{where} must be a list of [low, high] integer bins, not {sizes!r}")
    last = None
    for low, high in sizes:
        if low > high or low < 1:
            raise ConfigError(f"{where}: bin {[low, high]} is not low <= high with low >= 1")
        if last is not None and low <= last:
            raise ConfigError(f"{where}: bin {[low, high]} overlaps or is not above the bin ending at {last}")
        last = high


def check_entries(entries) -> list[str]:
    """The entry ids asked, in the plan's order (upper case); every one must be in ENTRIES (ConfigError)."""
    asked = [str(e).upper() for e in entries]
    unknown = [e for e in asked if e not in ENTRIES]
    if unknown or not asked:
        raise ConfigError(f"unknown or no entries {unknown or asked}; the entries are {', '.join(ENTRIES)}")
    return [e for e in ENTRIES if e in asked]


def check_filter_run(ref: str, allow_partial: bool, papers_sha: str) -> tuple[Path, dict, bool]:
    """(folder, run card, partial) of the filter run: it exists, is a measure run, read the papers file that
    data/prepared/ holds now (settings.papers_sha256), and is complete (upstream.check_upstream), or, with
    ``allow_partial``, still being written (partial = True). UpstreamError otherwise."""
    run_dir = runs.resolve_run(ref)
    card = runs.read_run_card(run_dir)
    if card is None:
        raise runs.UpstreamError(f"filter run {ref} does not exist ({run_dir})")
    if not is_measure_run(run_dir):
        raise runs.UpstreamError(f"filter run {ref} is not a measure run of plan v3 (settings.mode): the analysis reads its "
                                 "metric panel, finish reasons, multiple-choice orders and noise re-run")
    recorded = (card.get("settings") or {}).get("papers_sha256")
    if recorded != papers_sha:
        raise runs.UpstreamError(f"filter run {ref} read a papers file with sha256 {str(recorded)[:12]}, data/prepared/ holds "
                                 f"{papers_sha[:12]}: its answers would be scored against other true authors")
    if card.get("status") == runs.COMPLETE:
        return upstream.check_upstream(ref, None), card, False
    if not allow_partial:
        raise runs.UpstreamError(f"filter run {ref} is not complete (status {card.get('status')!r}); for a first look at a run "
                                 "still being written set allow_partial: true (the README then says partial)")
    print(f"[analysis] filter run {ref} is not complete (status {card.get('status')!r}): partial analysis")
    return run_dir, card, True


def check_compare_run(ref: str | None, model: str, papers_sha: str) -> tuple[Path | None, str | None]:
    """(folder, None) of the compare run when it can be read (exists, complete, the same model, the same papers
    file), else (None, why not): A2 is then skipped."""
    if not ref:
        return None, "no compare_run named"
    try:
        run_dir = upstream.check_upstream(ref, model or None)
    except runs.UpstreamError as e:
        return None, str(e)
    recorded = ((runs.read_run_card(run_dir) or {}).get("settings") or {}).get("papers_sha256")
    if recorded != papers_sha:
        return None, f"compare run {ref} read a papers file with sha256 {str(recorded)[:12]}, not today's {papers_sha[:12]}"
    return run_dir, None


def check_recall_states_run(ref: str | None, model: str) -> tuple[str | None, str | None]:
    """(the reference, None) of the E6 run E7 reads when it can be read: exists, complete, the filter run's model
    (common/upstream.check_upstream, which also asks for its files that are not in git), an E6 run (settings.entries) that
    holds its states (recall_states/measure.has_states); else (None, why not): that part of E7 is then left out."""
    if not ref:
        return None, "no recall_states_run named"
    try:
        with contextlib.redirect_stdout(io.StringIO()):   # check_upstream prints "Stopping." before it raises; this run goes on without that part
            run_dir = upstream.check_upstream(ref, model or None)
    except runs.UpstreamError as e:
        print(f"[analysis] E7: the E6 run cannot be read, that part is left out: {e}")
        return None, str(e)
    entries = list(((runs.read_run_card(run_dir) or {}).get("settings") or {}).get("entries") or [])
    if entries != list(MODEL_ENTRIES):
        return None, f"run {ref} computed the entries {entries}, not {list(MODEL_ENTRIES)}: it holds no recall states"
    if not has_states(run_dir):
        return None, f"E6 run {ref} holds no states here ({HIDDEN_FILE} and the names table; fetch them from the backup, docs/offsite_data.md)"
    return runs.run_ref(run_dir), None


def check_vectors_runs(refs, model: str) -> tuple[list[str], dict[str, str]]:
    """(the references that can be read, {reference: why not}) of the vectors runs E4 and E7 read: each complete
    (common/upstream.check_upstream) and made with the filter run's model (run.json ``model``)."""
    ok, problems = [], {}
    for ref in refs or []:
        try:
            run_dir = upstream.check_upstream(ref, None)
        except runs.UpstreamError as e:
            problems[ref] = str(e)
            continue
        other = str((runs.read_run_card(run_dir) or {}).get("model") or "")
        if other.lower() != model.lower():
            problems[ref] = f"vectors run {ref} used the model {other!r}, the filter run {model!r}"
            continue
        ok.append(runs.run_ref(run_dir))
    return ok, problems


def load_inputs(filter_dir: Path, compare_dir: Path | None, compare_problem: str | None, papers: list[dict],
                settings: dict) -> tuple[Inputs, dict]:
    """The Inputs of every entry, each input loaded through its owner (filter/results.py); an input that is
    missing or refused goes to ``missing`` with the reason. Returns the inputs and the scoring counts of the open
    answers (score_open)."""
    by_id = {p["paper_id"]: p for p in papers}
    inp, counts = Inputs(settings=settings, papers=by_id), {}
    try:
        rows = load_measure_open(filter_dir)
        if not rows:
            inp.missing[OPEN] = f"{OPEN_FILE} is missing or empty"
        else:
            inp.open, counts = score_open(rows, by_id)
            if inp.open.empty:
                inp.open = None
                inp.missing[OPEN] = f"no row of {OPEN_FILE} belongs to a paper of the papers file ({len(rows)} rows read)"
    except (ValueError, runs.UpstreamError) as e:
        inp.missing[OPEN] = str(e)
    try:
        rows = pd.DataFrame(load_measure_mc(filter_dir, kind=None))
        if rows.empty:
            inp.missing[MC] = f"{MC_FILE} is missing or empty"
        else:
            inp.mc = {k: g.reset_index(drop=True) for k, g in rows.groupby("kind", sort=False)}
    except (ValueError, runs.UpstreamError) as e:
        inp.missing[MC] = str(e)
    try:
        noise = load_noise_rows(filter_dir)
        if noise:
            inp.noise, counts["noise"] = score_open(noise, by_id)   # scored by the same panel as the first answers
        else:
            inp.missing[NOISE] = f"{NOISE_FILE} is missing or empty (the run had no noise re-run, or it is not written yet)"
    except ValueError as e:
        inp.missing[NOISE] = str(e)
    if compare_dir is None:
        inp.missing[COMPARE] = compare_problem or "no compare run"
    else:
        try:
            inp.compare = score_compare(load_open_answers(compare_dir), by_id)
        except (ValueError, KeyError) as e:
            inp.missing[COMPARE] = f"its open answers cannot be read: {e}"
    return inp, counts


def run_steer_partial(steer_runs: list[dict], metrics, pool_layers, entries=None, tag: str | None = None,
                      run_dir: str | Path | None = None, experiment: str | Path | None = None, papers: list[dict] | None = None) -> Path:
    """E5 on the shard folders of ``steer_runs`` (``[{run, shards}, ...]``), every check before a row is read, the intervals as base.yaml
    ``analysis`` sets them; into data/runs/analysis/<date>_<model>_<tag>/ (``run_dir``: another; tag default steer-partial), with its figures."""
    if entries is not None and check_entries(entries) != list(STEER_ENTRIES):
        raise ConfigError(f"a steer run is read by {', '.join(STEER_ENTRIES)} alone, a run of its own; asked {list(entries)}")
    items = steer_partial.check_steer_runs(steer_runs)
    metrics, pool_layers = steer_partial.check_options(metrics, pool_layers)
    cfg = analysis_settings()
    shards, model = open_runs(items)
    settings = {"step": STAGE, "steer_runs": items, "entries": list(STEER_ENTRIES), "metrics": metrics, "pool_layers": pool_layers,
                "n_bootstrap": int(cfg["n_bootstrap"]), "bootstrap_seed": int(cfg["bootstrap_seed"]), "ci_level": float(cfg["ci_level"])}
    out = Path(run_dir) if run_dir else runs_dir(STAGE) / runs.run_id(model, tag or "steer-partial")
    runs.check_not_finished(out)                # refused before the rows are read; the folder is made after (no empty one left)
    result, partial, files = look(shards, metrics, pool_layers, settings, papers)
    out.mkdir(parents=True, exist_ok=True)
    runs.check_settings(out, settings)
    write_steer_partial_run(out, result, settings, model=model, upstream_runs=[runs.run_ref(d) for _, dirs, _ in shards for d in dirs],
                            inputs={k: runs.file_entry(f) for k, f in files.items()}, partial=partial, experiment=experiment)
    print(f"[analysis] E5: {partial['n_finished']} of {partial['n_settings']} settings finished, {partial['n_cells_finished']} of "
          f"{partial['n_cells']} cells, {len(items)} steer run(s) -> {out}")
    return out


def run_analysis(filter_run: str | None = None, compare_run: str | None = None, entries=None,
                 allow_partial: bool | None = None, vectors_runs: list[str] | None = None, tag: str | None = None, run_dir: str | Path | None = None,
                 recall_states_run: str | None = None, experiment: str | Path | None = None, papers: list[dict] | None = None, steer_run: str | None = None,
                 shards=None, steer_runs: list[dict] | None = None, metrics=None, pool_layers=None, split_tag: str | None = None, parts=None, groups=None,
                 limit: int | None = None, recall: dict | None = None, cpu_only: bool = False, states_run: str | None = None,
                 loaded=None, accept_code_change: str | None = None) -> Path:
    """The entry point of scripts/analysis/run.py: the entries asked (default all of FILTER_ENTRIES) on ``filter_run``
    (``compare_run`` for A2, ``vectors_runs`` for E4 and E7, ``recall_states_run`` for E7), written to
    data/runs/analysis/<date>_<model>_<tag>/ (``run_dir``: another folder);
    with ``steer_runs`` (or one run as ``steer_run`` with ``shards``), E5 alone (run_steer_partial); with E6 among the
    entries, E6 alone (recall_states/run.py: the filter run's answers of the papers of ``split_tag`` / ``parts`` / ``groups`` / ``limit``, ``recall`` its grid options,
    ``cpu_only`` and ``states_run`` its CPU-only ways, ``accept_code_change`` the user's reason to continue its CPU part
    across a code change, ``loaded`` a (model, tokenizer) for the tests). ``papers`` (tests
    only) replaces the content of data/prepared/papers_9108.csv; the filter run must still record that file's sha256.
    A finished run under data/runs/ is never rewritten. Returns the run folder."""
    check_experiment(experiment)
    steer_runs, shards = steer_partial.runs_named(steer_run, shards, steer_runs)
    recall = {k: v for k, v in (recall or {}).items() if v is not None} or None
    asked = check_entries(entries) if entries is not None else []
    if set(asked) & set(MODEL_ENTRIES):
        if asked != list(MODEL_ENTRIES) or steer_runs:
            raise ConfigError(f"{', '.join(MODEL_ENTRIES)} loads the model and is a run of its own: asked {asked}" + (" with a steer run" if steer_runs else ""))
        if not filter_run:
            raise ConfigError("E6 reads a filter run's answers: --filter-run filter/<run id> (or filter_run: in the experiment file)")
        papers_sha = sha256_file(papers_file())
        filter_dir, card, _ = check_filter_run(filter_run, False, papers_sha)
        return run_recall_states(filter_dir, card, papers_sha, split_tag, parts, groups, limit, recall, tag, run_dir, experiment,
                                 cpu_only, states_run, papers, loaded, accept_code_change)
    given = [k for k, v in (("split", split_tag), ("papers.parts", parts), ("papers.groups", groups), ("papers.limit", limit),
                            ("grid options", recall), ("--cpu-only", cpu_only), ("--states-run", states_run),
                            ("--accept-code-change", accept_code_change)) if v]
    if given:
        raise ConfigError(f"{', '.join(given)} belong to {', '.join(MODEL_ENTRIES)}: ask for that entry alone (grid.entries: [E6])")
    if steer_runs:
        other = [k for k, v in (("filter_run", filter_run), ("compare_run", compare_run), ("vectors_runs", vectors_runs),
                                ("recall_states_run", recall_states_run), ("allow_partial", allow_partial)) if v]
        if other:
            raise ConfigError(f"{', '.join(STEER_ENTRIES)} reads the steer runs alone: {', '.join(other)} belong to a filter-run analysis")
        return run_steer_partial(steer_runs, metrics, pool_layers, entries, tag, run_dir, experiment, papers)
    given = [k for k, v in zip(STEER_OPTIONS, (shards, metrics, pool_layers)) if v is not None]
    if given:
        raise ConfigError(f"{', '.join(given)} belong to {', '.join(STEER_ENTRIES)}: name the steer runs (--steer-run steer/<run id>, or steer_runs)")
    settings_cfg = analysis_settings()
    entries = check_entries(entries if entries is not None else FILTER_ENTRIES)
    if set(entries) & set(STEER_ENTRIES):
        raise ConfigError(f"{', '.join(STEER_ENTRIES)} reads steer runs, as a run of its own: --steer-run steer/<run id> --shards N, or steer_runs")
    allow_partial = bool(allow_partial)
    if not filter_run:
        raise ConfigError("name the filter run: --filter-run filter/<run id> (or filter_run: in the experiment file)")
    papers_sha = sha256_file(papers_file())
    filter_dir, card, partial = check_filter_run(filter_run, allow_partial, papers_sha)
    model = str(card.get("model") or "unknown-model")
    compare_dir, compare_problem = (check_compare_run(compare_run, model, papers_sha) if "A2" in entries
                                    else (None, "A2 not asked"))
    vectors_ok, vectors_problems = check_vectors_runs(vectors_runs if set(entries) & set(VECTORS_ENTRIES) else [], model)
    recall_ok, recall_problem = (check_recall_states_run(recall_states_run, model) if "E7" in entries
                                 else (None, "E7 not asked"))
    filter_ref = runs.run_ref(filter_dir)
    settings = {"step": STAGE, "filter_run": filter_ref, "compare_run": runs.run_ref(compare_dir) if compare_dir else compare_run,
                "vectors_runs": list(vectors_runs or []), "recall_states_run": recall_states_run, "entries": entries,
                "allow_partial": allow_partial, **settings_cfg, "papers_sha256": papers_sha}
    out = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, model, tag or "full")
    runs.check_settings(out, settings)          # a finished run or other settings in the folder: refused before any table

    inp, counts = load_inputs(filter_dir, compare_dir, compare_problem, papers or load_candidate_papers(), settings_cfg)
    inp.vectors_runs = vectors_ok
    inp.missing.update({f"vectors run {ref}": why for ref, why in vectors_problems.items()})
    inp.recall_states_run = recall_ok
    if recall_problem:
        inp.missing[direction_cosines.RECALL_STATES] = recall_problem
    results, skipped = {}, {}
    for e in entries:
        try:
            results[e] = ENTRY_FUNCTIONS[e](inp)
        except SkipEntry as why:
            skipped[e] = str(why)
    files = {"papers": papers_file(), "open": filter_dir / OPEN_FILE, "mc": filter_dir / MC_FILE, "noise": filter_dir / NOISE_FILE,
             **({"compare_open": compare_dir / OPEN_FILE} if compare_dir else {}),
             **{f"states:{ref}": runs.resolve_run(ref) / STATES_FILE for ref in vectors_ok},
             **({f"diffs:{ref}": diffs_file(*diffs_source(ref)) for ref in vectors_ok} if "E7" in entries else {}),
             **({f"recall_states:{recall_ok}": runs.resolve_run(recall_ok) / HIDDEN_FILE,
                 f"recall_names:{recall_ok}": runs.resolve_run(recall_ok) / entry_file("E6", NAMES)} if recall_ok else {})}
    inputs = {k: runs.file_entry(f) for k, f in files.items() if f.exists()}
    n_open = 0 if inp.open is None else len(inp.open)
    partial_info = {"filter_status": card.get("status"), "n_papers": n_open} if partial else None
    write_run(out, inp, results, skipped, settings, model=model,
              upstream_runs=[filter_ref, *([runs.run_ref(compare_dir)] if compare_dir else []), *vectors_ok, *([recall_ok] if recall_ok else [])],
              inputs=inputs,
              checks={"open_answers": counts, **{e: r.checks for e, r in results.items() if r.checks}},
              partial=partial_info, missing=inp.missing, experiment=experiment)
    print(f"[analysis] {len(results)} entries, {len(skipped)} skipped, {n_open} papers"
          + (" (partial)" if partial else "") + f" -> {out}")
    return out
