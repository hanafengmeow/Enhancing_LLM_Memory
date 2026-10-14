"""Step 1 (filter): which papers does the model KNOW, and which can it SAY? The entry points of the
scripts in scripts/filter/: ``run_local`` (the original weights on a GPU: the old one-question-at-a-time
path of runner.py, or, with ``kinds``, the batched measure path of plan v3 in measure/run.py),
``run_openrouter`` (hosted models, paid) and ``summarize`` (with ``rebuild_check``, the refactor check
of a finished run). The papers of an old-mode run are grouped by groups.py and written up by
report.py; a measure run is written up by measure/report.py. Output: data/runs/filter/<date>_<model>_<tag>/.
"""

from __future__ import annotations

import filecmp
import shutil
import tempfile
from pathlib import Path

from ...common import runs
from ...common.config import ConfigError, model_spec
from .results import BINS_FILE, GROUPS_FILE, MC_FILE, NOISE_FILE, OPEN_FILE, is_measure_run, list_runs
from .runner import run_filter

REBUILT_FILES = (GROUPS_FILE, BINS_FILE, "README.md")   # compared by rebuild_check; the summaries are the two CSVs
MEASURE_REBUILT_FILES = (BINS_FILE, "README.md")        # a measure run has no paper_groups.csv


# ── entry points of the scripts ──────────────────────────────────────────────

def run_local(model: str | None = None, limit: int | None = None, tag: str | None = None,
              run_dir: str | None = None, resume: bool = True, modes: list[str] | None = None,
              n_shuffles: int | None = None, experiment: str | None = None, kinds: list[str] | None = None,
              n_orders: int | None = None, batch_size: int | None = None, mc_batch_size: int | None = None,
              noise_rerun: int | None = None, noise_batch_size: int | None = None) -> Path:
    """Load the model (a models.yaml name; default base.yaml -> model.default), ask every question,
    then summarise the run. With ``kinds`` (the experiment's ``grid.kinds``, e.g. ``[team, team_b,
    coauthor]``) the measure path of plan v3 runs (measure/run.py: batched open answers with the metric
    panel, the multiple choice in its stored orders, the noise re-run); without it the old path (runner.py:
    one question at a time, the MC modes of ``modes``). On the measure path every check that needs no
    model runs before the model is loaded (``plan_measure``); a folder that already holds a complete run
    (a later task of a cluster chain) is reported and returned without loading anything, so job.sh still
    cancels the waiting tasks and publishes."""
    from ...llm.local import load_model
    from .report import summarize_run

    hf_id = model_spec(model)["hf_id"]
    card_fields = runs.experiment_entry(experiment)
    if kinds:
        from .measure.run import plan_measure, run_measure
        plan = plan_measure(hf_id, run_dir=run_dir, limit=limit, tag=tag, resume=resume, kinds=kinds,
                            n_orders=n_orders, batch_size=batch_size, mc_batch_size=mc_batch_size,
                            noise_rerun=noise_rerun, noise_batch_size=noise_batch_size, card_fields=card_fields)
        if plan.finished:
            print(f"[filter] {runs.run_ref(plan.out_dir)} is already complete: nothing to do, not rewritten "
                  "(a later task of a chain; --rebuild-check of scripts/filter/summarize.py compares a rebuild)")
            return plan.out_dir
        print(f"loading {hf_id} ...")
        m, tokenizer = load_model(hf_id)
        out_dir = run_measure(m, tokenizer, hf_id, plan=plan)
    else:
        from .backends import LocalBackend
        print(f"loading {hf_id} ...")
        m, tokenizer = load_model(hf_id)
        backend = LocalBackend(m, tokenizer, hf_id=hf_id)
        out_dir = run_filter(backend, run_dir=run_dir, limit=limit, resume=resume, modes=modes, tag=tag,
                             n_shuffles=n_shuffles, card_fields=card_fields)
    summarize_run(out_dir)
    print(f"done -> {out_dir}")
    return out_dir


def run_openrouter(models: list[str], limit: int | None = None, tag: str | None = None,
                   run_dir: str | None = None, workers: int = 8, resume: bool = True,
                   modes: list[str] | None = None, n_shuffles: int | None = None,
                   experiment: str | None = None) -> list[Path]:
    """The same filter on hosted models (models.yaml names; needs the OpenRouter key; costs money). One
    run folder per model; the raw responses of each run are packed into raw.tar.gz; a comparison
    table is printed at the end."""
    from ...llm import openrouter
    from .backends import OpenRouterBackend, check_model_ids
    from .compare import compare_runs
    from .report import summarize_run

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


def rebuilt_files(run_dir: str | Path) -> tuple[str, ...]:
    """The files ``rebuild_check`` compares: the summaries and the README of an old-mode run
    (``REBUILT_FILES``) or of a measure run (``MEASURE_REBUILT_FILES``)."""
    return MEASURE_REBUILT_FILES if is_measure_run(run_dir) else REBUILT_FILES


def rebuild_check(run_dir: str | Path) -> dict[str, bool]:
    """The refactor check of done.md: the summaries of a run (``paper_groups.csv``, ``bin_table.csv``)
    and its ``README.md`` are rebuilt from its answer files and run.json in a temporary folder and
    compared byte for byte with the files in the run folder, which is not touched. Returns
    ``{file: identical}`` for ``rebuilt_files(run_dir)`` (a file the run lacks counts as not identical)."""
    from .report import summarize_run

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
    """Group the papers of one run (default: every run in data/runs/filter/) and print the per-bin table.
    A finished run is never rewritten: it is skipped when every run is summarised and refused when named
    with ``run_dir``. With ``compare_rebuild`` (--rebuild-check) nothing is written: ``rebuild_check``
    rebuilds the summaries in a temporary folder and compares them byte for byte with the run's files."""
    from .report import summarize_run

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
