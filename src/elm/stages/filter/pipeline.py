"""Step 1 (filter): which papers does the model KNOW, and which can it SAY? The entry points of the
scripts in scripts/filter/: ``run_local`` (the original weights on a GPU: the batched measure path of plan v3,
measure/run.py, unless ``old_path`` asks for the one-question-at-a-time path of the 10/5 runs, old/runner.py,
which is kept only for their record: no plan-v3 stage accepts its output), ``run_openrouter`` (hosted models,
paid; the old path), ``summarize`` (with ``rebuild_check``, the refactor check of a finished run) and
``compare_models`` (old-path runs side by side). ``summarize_run`` writes up a run of either path: a measure
run with measure/report.py, an old-path run with old/report.py. Before anything is loaded, the keys of the
experiment file are checked against those the chosen path reads (``check_experiment``). Output:
data/runs/filter/<date>_<model>_<tag>/.
"""

from __future__ import annotations

import filecmp
import shutil
import tempfile
from pathlib import Path

from ...common import runs
from ...common.config import ConfigError, check_experiment as check_experiment_file, model_spec
from .results import BINS_FILE, GROUPS_FILE, MC_FILE, NOISE_FILE, OPEN_FILE, STAGE, is_measure_run, list_runs

OLD_REBUILT_FILES = (GROUPS_FILE, BINS_FILE, "README.md")   # compared by rebuild_check; the summaries are the two CSVs
MEASURE_REBUILT_FILES = (BINS_FILE, "README.md")            # a measure run has no paper_groups.csv

# The keys of an experiment file this stage reads (config/experiments/README.md), per level; any other key is
# refused before anything is loaded, so a misspelt key never falls back to a default unnoticed. The grid of
# the measure path: kinds, orders and measure/run.py's OPTION_KEYS (read there, since that module needs torch).
TOP_KEYS = ("description", "stage", "model", "tag", "backend", "papers", "grid")
PAPERS_KEYS = ("limit",)
OLD_GRID_KEYS = ("mc_modes", "n_shuffles")                  # the old path on a local model
OPENROUTER_GRID_KEYS = (*OLD_GRID_KEYS, "workers")          # the old path on OpenRouter


# ── entry points of the scripts ──────────────────────────────────────────────

def run_local(model: str | None = None, limit: int | None = None, tag: str | None = None,
              run_dir: str | None = None, resume: bool = True, experiment: str | None = None,
              old_path: bool = False, kinds: list[str] | None = None, n_orders: int | None = None,
              batch_size: int | None = None, mc_batch_size: int | None = None, noise_rerun: int | None = None,
              noise_batch_size: int | None = None, mass_check_orders: int | None = None,
              top_tokens: int | None = None, modes: list[str] | None = None,
              n_shuffles: int | None = None, shard: tuple[int, int] | None = None,
              merge_shards: int | None = None, accept_code_change: str | None = None) -> Path:
    """Load the model (a models.yaml name; default base.yaml -> model.default), ask every question,
    then summarise the run. By default the measure path of plan v3 runs (measure/run.py: batched open
    answers with the metric panel, the multiple choice of ``kinds`` in its stored orders, the noise
    re-run; an option left as None takes its default from base.yaml filter.measure); every check that
    needs no model runs before the model is loaded (``plan_measure``), and a folder that already holds a
    complete run (a later task of a cluster chain) is reported and returned without loading anything, so
    job.sh still cancels the waiting tasks and publishes. ``shard`` = (K, N): the measure path on papers K,
    K+N, ... into the shard folder ``<tag>.shard<K>of<N>`` (common/shards.py); ``merge_shards`` = N: no model is
    loaded, the N shard folders of this run are merged into ``<date>_<model>_<tag>`` (or ``run_dir``) and
    summarised (measure/merge.py). With ``old_path``
    the old path runs instead (old/runner.py: one question at a time, the MC modes of ``modes``; it is
    not sharded). Each path refuses the other's options (``check_path_options``) and the experiment keys it
    does not read (``check_experiment``). ``accept_code_change``: the user's reason to continue this run across a code change that could change a run's rows in general (--accept-code-change; measure path only, plan_measure; runs.check_settings records it in run.json)."""
    from ...llm.loading import load_model

    check_path_options(old_path,
                       measure={"kinds": kinds, "orders": n_orders, "batch_size": batch_size,
                                "mc_batch_size": mc_batch_size, "noise_rerun": noise_rerun,
                                "noise_batch_size": noise_batch_size, "mass_check_orders": mass_check_orders,
                                "top_tokens": top_tokens, "shard": shard, "merge_shards": merge_shards,
                                "accept_code_change": accept_code_change},
                       old={"mc_modes": modes, "n_shuffles": n_shuffles})
    hf_id = model_spec(model)["hf_id"]
    card_fields = runs.experiment_entry(experiment)
    if merge_shards is not None:
        from .measure.merge import merge_measure
        from .measure.run import OPTION_KEYS
        check_experiment(experiment, ("kinds", "orders", *OPTION_KEYS))
        out_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, hf_id, tag or runs.default_tag(limit))
        merge_measure(out_dir, int(merge_shards))
        print(f"done -> {out_dir}")
        return out_dir
    if old_path:
        from .old.backends import LocalBackend
        from .old.runner import run_filter
        check_experiment(experiment, OLD_GRID_KEYS)
        print(f"loading {hf_id} ...")
        m, tokenizer = load_model(hf_id)
        backend = LocalBackend(m, tokenizer, hf_id=hf_id)
        out_dir = run_filter(backend, run_dir=run_dir, limit=limit, resume=resume, modes=modes, tag=tag,
                             n_shuffles=n_shuffles, card_fields=card_fields)
    else:
        from .measure.run import OPTION_KEYS, plan_measure, run_measure
        check_experiment(experiment, ("kinds", "orders", *OPTION_KEYS))
        plan = plan_measure(hf_id, run_dir=run_dir, limit=limit, tag=tag, resume=resume, kinds=kinds,
                            n_orders=n_orders, batch_size=batch_size, mc_batch_size=mc_batch_size,
                            noise_rerun=noise_rerun, noise_batch_size=noise_batch_size,
                            mass_check_orders=mass_check_orders, top_tokens=top_tokens, card_fields=card_fields,
                            shard=shard, accept_code_change=accept_code_change)
        if plan.finished:
            print(f"[filter] {runs.run_ref(plan.out_dir)} is already complete: nothing to do, not rewritten "
                  "(a later task of a chain; --rebuild-check of scripts/filter/summarize.py compares a rebuild)")
            return plan.out_dir
        print(f"loading {hf_id} ...")
        m, tokenizer = load_model(hf_id)
        out_dir = run_measure(m, tokenizer, hf_id, plan=plan)
    summarize_run(out_dir)
    print(f"done -> {out_dir}")
    return out_dir


def check_path_options(old_path: bool, measure: dict, old: dict) -> None:
    """Each path refuses the options of the other (``measure`` and ``old``: {option name: value}, None =
    not given): an old-path experiment file (grid.mc_modes) never runs the measure path with its defaults
    unnoticed, and a measure option is never silently dropped by the old path (ConfigError)."""
    given = [name for name, value in (measure if old_path else old).items() if value is not None]
    if given and old_path:
        raise ConfigError(f"{', '.join(given)}: options of the measure path, which --old-path does not run; "
                          "leave out --old-path (the measure path is the default)")
    if given:
        raise ConfigError(f"{', '.join(given)}: options of the old path (one question at a time, the record of the "
                          "10/5 runs; no plan-v3 stage accepts its output): add --old-path to run it, or leave them out "
                          "for the measure path")


def check_experiment(experiment: str | Path | None, grid_keys) -> None:
    """The experiment file (if any) holds only keys this entry point reads: TOP_KEYS at the top level,
    PAPERS_KEYS in ``papers`` and ``grid_keys`` in ``grid`` (common.config.check_keys; ConfigError names the
    unknown keys). Without it a typo such as ``mc_batch_sise`` would run with the base.yaml value unnoticed."""
    check_experiment_file(experiment, STAGE, {None: TOP_KEYS, "papers": PAPERS_KEYS, "grid": grid_keys})


def run_openrouter(models: list[str], limit: int | None = None, tag: str | None = None,
                   run_dir: str | None = None, workers: int = 8, resume: bool = True,
                   modes: list[str] | None = None, n_shuffles: int | None = None,
                   experiment: str | None = None) -> list[Path]:
    """The old path on hosted models (models.yaml names; needs the OpenRouter key; costs money). One
    run folder per model; the raw responses of each run are packed into raw.tar.gz; a comparison
    table is printed at the end."""
    from ...llm import openrouter
    from .old.backends import OpenRouterBackend, check_model_ids
    from .old.compare import compare_runs
    from .old.runner import run_filter

    check_experiment(experiment, OPENROUTER_GRID_KEYS)              # before the first network call
    if not models:
        raise ConfigError("name at least one model: --models qwen3-32b (or model: in the experiment file)")
    specs = [model_spec(m) for m in models]
    hosted = [s for s in specs if not s.get("openrouter_id")]
    if hosted:
        raise ConfigError(f"no openrouter_id in config/models.yaml for {[s['name'] for s in hosted]}")
    models = [s["openrouter_id"] for s in specs]
    check_model_ids(models)
    try:
        openrouter.get_key()  # fail early if the key is missing (never printed)
    except RuntimeError as e:
        raise SystemExit(str(e))
    if run_dir and len(models) != 1:
        raise SystemExit("--run-dir continues ONE run folder, so give exactly one model with it")

    out_dirs = []
    for m in models:
        backend = OpenRouterBackend(m)
        out_dir = run_filter(backend, run_dir=run_dir, limit=limit, resume=resume, n_workers=workers,
                             modes=modes, tag=tag, n_shuffles=n_shuffles, card_fields=runs.experiment_entry(experiment))
        print("[filter] summarising; the raw responses of this run are packed into raw.tar.gz ...")
        summarize_run(out_dir, pack_raw=True)      # one write of run.json: a run that is complete after it is never rewritten
        out_dirs.append(out_dir)

    print("\n=== model comparison (this run) ===")
    table = compare_runs(out_dirs)
    print(table.round(3).to_string() if not table.empty else "(no complete results)")
    return out_dirs


def compare_models(name: str | None = None):
    """Every old-path run of data/runs/filter/ in one table (old/compare.py: one row per run with its group
    counts; a measure run has no groups and is left out); with ``name`` it is also saved as a comparison run."""
    from .old.compare import compare_models as compare_old_runs
    return compare_old_runs(name)


# ── summaries ────────────────────────────────────────────────────────────────

def summarize_run(run_dir: str | Path, write: bool = True, verbose: bool = True, pack_raw: bool = False):
    """Write up one run of either path, chosen by its run card (``results.is_measure_run``): a measure run
    with measure/report.summarize_measure (bin_table.csv, run.json, README.md), an old-path run with
    old/report.summarize_old (also paper_groups.csv; ``pack_raw``: the raw OpenRouter responses into
    raw.tar.gz). Returns the per-paper and the per-bin table. A finished run under data/runs/ is refused
    before anything is written."""
    if is_measure_run(run_dir):
        from .measure.report import summarize_measure
        return summarize_measure(run_dir, write=write, verbose=verbose)
    from .old.report import summarize_old
    return summarize_old(run_dir, write=write, verbose=verbose, pack_raw=pack_raw)


def rebuilt_files(run_dir: str | Path) -> tuple[str, ...]:
    """The files ``rebuild_check`` compares: the summaries and the README of an old-path run
    (``OLD_REBUILT_FILES``) or of a measure run (``MEASURE_REBUILT_FILES``)."""
    return MEASURE_REBUILT_FILES if is_measure_run(run_dir) else OLD_REBUILT_FILES


def rebuild_check(run_dir: str | Path) -> dict[str, bool]:
    """The refactor check of done.md: the summaries of a run (``bin_table.csv``, and ``paper_groups.csv``
    of an old-path run) and its ``README.md`` are rebuilt from its answer files and run.json in a temporary
    folder and compared byte for byte with the files in the run folder, which is not touched. Returns
    ``{file: identical}`` for ``rebuilt_files(run_dir)`` (a file the run lacks counts as not identical)."""
    run_dir = Path(run_dir)
    with tempfile.TemporaryDirectory(prefix="elm_rebuild_") as tmp:
        copy = Path(tmp) / run_dir.name
        copy.mkdir()
        for name in (MC_FILE, OPEN_FILE, NOISE_FILE, runs.RUN_CARD, "run.log"):
            if (run_dir / name).exists():
                shutil.copy(run_dir / name, copy / name)
        summarize_run(copy, verbose=False)
        return {name: (run_dir / name).exists() and (copy / name).exists()
                and filecmp.cmp(copy / name, run_dir / name, shallow=False) for name in rebuilt_files(run_dir)}


def summarize(run_dir: str | None = None, compare_rebuild: bool = False) -> list[Path]:
    """Summarise one run (default: every run in data/runs/filter/) and print the per-bin table.
    A finished run is never rewritten: it is skipped when every run is summarised and refused when named
    with ``run_dir``. With ``compare_rebuild`` (--rebuild-check) nothing is written: ``rebuild_check``
    rebuilds the summaries in a temporary folder and compares them byte for byte with the run's files."""
    run_dirs = [Path(run_dir)] if run_dir else list_runs()
    if not run_dirs:
        print("no filter runs found in data/runs/filter/")
    for d in run_dirs:
        if compare_rebuild:
            same = rebuild_check(d)
            for name, ok in same.items():
                print(f"[filter] {d.name}: {name} rebuilt {'byte-identical' if ok else 'DIFFERENT'}")
            summaries = all(ok for name, ok in same.items() if name != "README.md")
            print(f"[filter] {d.name}: summaries {'byte-identical' if summaries else 'DIFFERENT'} (the run folder was not touched)")
        elif not run_dir and runs.is_finished(d):
            print(f"[filter] {d.name}: complete, not rewritten (--run-dir {d} --rebuild-check compares a rebuild)")
        else:
            summarize_run(d)
    return run_dirs
