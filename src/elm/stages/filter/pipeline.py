"""Step 1 (filter): which papers does the model KNOW, and which can it SAY? The entry points of the
scripts in scripts/filter/: ``run_local`` (the original weights on a GPU), ``run_openrouter`` (hosted
models, paid) and ``summarize``. The questions are asked by runner.py; the papers are grouped by
groups.py and written up by report.py. Output: data/runs/filter/<date>_<model>_<tag>/.
"""

from __future__ import annotations

from pathlib import Path

from ...common import runs
from ...common.config import ConfigError, model_spec
from .results import list_runs
from .runner import run_filter


# ── entry points of the scripts ──────────────────────────────────────────────

def run_local(model: str | None = None, limit: int | None = None, tag: str | None = None,
              run_dir: str | None = None, resume: bool = True, modes: list[str] | None = None,
              n_shuffles: int | None = None, experiment: str | None = None) -> Path:
    """Load the model (a models.yaml name; default base.yaml -> model.default), ask every question,
    then summarise the run."""
    from ...llm.local import load_model
    from .backends import LocalBackend
    from .report import summarize_run

    hf_id = model_spec(model)["hf_id"]
    print(f"loading {hf_id} ...")
    m, tokenizer = load_model(hf_id)
    backend = LocalBackend(m, tokenizer, hf_id=hf_id)
    out_dir = run_filter(backend, run_dir=run_dir, limit=limit, resume=resume, modes=modes, tag=tag,
                         n_shuffles=n_shuffles, card_fields=runs.experiment_entry(experiment))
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
    from .report import refresh_run, summarize_run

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
        summarize_run(out_dir)
        print("[filter] packing the raw responses of this run into raw.tar.gz ...")
        refresh_run(out_dir, pack_raw=True)
        out_dirs.append(out_dir)

    print("\n=== model comparison (this run) ===")
    table = compare_runs(out_dirs)
    print(table.round(3).to_string() if not table.empty else "(no complete results)")
    return out_dirs


def summarize(run_dir: str | None = None) -> list[Path]:
    """Group the papers of one run (default: every run in data/runs/filter/) and print the per-bin table."""
    from .report import summarize_run

    run_dirs = [Path(run_dir)] if run_dir else list_runs()
    if not run_dirs:
        print("no filter runs found in data/runs/filter/")
    for d in run_dirs:
        summarize_run(d)
    return run_dirs
