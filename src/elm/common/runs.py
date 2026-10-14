"""Run folders: one folder per run, the same way for every stage.

Layout (see data/README.md):

    data/runs/<stage>/<run id>/             one run: run.json, README.md, result files
    data/runs/vectors/<method>/<run id>/    vector runs, grouped by method
    data/runs/<stage>/<date>_compare-<name>/   a comparison of several runs of one stage
    data/INDEX.md                           one row per run

Run id = ``<date>_<model>_<tag>``, for example ``2026-10-05_qwen3-32b_full``.
The same date, model and tag give the same folder, so running the same
command again continues the run. A run folder is never reused for a different
configuration: ``check_settings`` refuses, and the user picks a new tag.

A run is named elsewhere by its reference ``<stage>/<run id>`` (vectors:
``vectors/<method>/<run id>``), never by a path; ``resolve_run`` finds the folder
and ``check_upstream`` checks it before a stage uses it. data/INDEX.md is rebuilt
in full from every run.json whenever a run card is written.

A finished run (``status: complete`` in the run.json of a folder under data/runs/) is never
rewritten: ``check_settings`` and ``write_run_card`` refuse with ``FinishedRunError``. A copy of
its files outside data/runs/ (a test folder, the ``--rebuild-check`` of scripts/filter/summarize.py)
can be rebuilt freely, so the code can be checked against the stored result.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from .config import ROOT, path, runs_dir
from .files import sha256_file

RUN_CARD = "run.json"
INDEX_FILE = "INDEX.md"
RUN_DATE_ENV = "ELM_RUN_DATE"   # set by scripts/cluster/submit.sh: every task of a job array continues the same run
INDEX_HEADER = ("# Index of runs\n\n"
                "One row per run, oldest first. The run folder holds `run.json` (all settings) and a\n"
                "`README.md` that explains every file and column. Rebuilt in full from the run.json files\n"
                "by `src/elm/common/runs.py` whenever a run card is written; never edit it by hand.\n\n"
                "| Date | Stage | Run folder | Model | Papers | Result in one line |\n"
                "|------|-------|------------|-------|--------|--------------------|\n")


class RunConfigError(RuntimeError):
    """The run folder already holds a run with different settings."""


class UpstreamError(RuntimeError):
    """An earlier run this run needs is missing, not complete, or made with another model."""


class FinishedRunError(RuntimeError):
    """The run folder holds a complete run: finished runs are never rewritten (data.md)."""


# ── names ────────────────────────────────────────────────────────────────────

def file_entry(file: str | Path) -> dict:
    """``{"file": path relative to the project, "sha256": ...}`` for run.json."""
    file = Path(file)
    try:
        rel = str(file.resolve().relative_to(ROOT))
    except ValueError:
        rel = str(file)
    return {"file": rel, "sha256": sha256_file(file)}


def experiment_entry(experiment: str | Path | None) -> dict:
    """``{"experiment": {"file", "sha256"}}`` for run.json when the run came from an experiment file, else {}."""
    if not experiment:
        return {}
    p = Path(experiment)
    return {"experiment": file_entry(p if p.is_absolute() or p.exists() else ROOT / p)}


def model_slug(model: str) -> str:
    """``"qwen/qwen3-32b"`` or ``"Qwen/Qwen3-32B"`` -> ``"qwen3-32b"``."""
    return model.split("/")[-1].lower().replace("_", "-")


def slug(model_id: str) -> str:
    """``"qwen/qwen3-8b"`` -> ``"qwen__qwen3-8b"`` (a folder-safe model id)."""
    return model_id.replace("/", "__")


def today() -> str:
    """Today's date, or the date in ELM_RUN_DATE if set (a chained cluster job keeps its first day)."""
    return os.environ.get(RUN_DATE_ENV) or _dt.date.today().isoformat()


def run_id(model: str, tag: str, date: str | None = None) -> str:
    return f"{date or today()}_{model_slug(model)}_{tag}"


def default_tag(limit: int | None) -> str:
    """The tag of a run without --tag: ``full``, or ``smoke<N>`` for a smoke test on N papers."""
    return f"smoke{limit}" if limit else "full"


def compare_run_id(name: str, date: str | None = None) -> str:
    """``<date>_compare-<name>``: the run id of a comparison of several runs of one stage."""
    return f"{date or today()}_compare-{name}"


def new_run_dir(stage: str, model: str, tag: str, date: str | None = None, method: str | None = None) -> Path:
    """``data/runs/<stage>/[<method>/]<date>_<model>_<tag>/`` (created if missing)."""
    base = runs_dir(stage) / method if method else runs_dir(stage)
    d = base / run_id(model, tag, date)
    d.mkdir(parents=True, exist_ok=True)
    return d


def new_compare_dir(stage: str, name: str, date: str | None = None) -> Path:
    """``data/runs/<stage>/<date>_compare-<name>/`` (created if missing)."""
    d = runs_dir(stage) / compare_run_id(name, date)
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_ref(run_dir: str | Path) -> str:
    """The reference of a run folder: its path below data/runs/ (``filter/2026-10-05_qwen3-32b_full``)."""
    run_dir = Path(run_dir).resolve()
    try:
        return run_dir.relative_to(runs_root().resolve()).as_posix()
    except ValueError:
        return str(run_dir)


def resolve_run(ref: str | Path) -> Path:
    """The folder of a run reference (``filter/<run id>``, ``vectors/<method>/<run id>``).
    A path to an existing folder is accepted too, for the command-line flags that take one."""
    p = Path(ref)
    if p.is_absolute():
        return p
    under_runs = runs_root() / p
    for candidate in (under_runs, p.resolve(), ROOT / p):
        if candidate.is_dir():
            return candidate
    return under_runs


def runs_root() -> Path:
    """data/runs/"""
    return path("data") / "runs"


def is_real_run(run_dir: str | Path) -> bool:
    """True for a folder under data/runs/ (not a test folder or a temporary copy)."""
    return runs_root().resolve() in Path(run_dir).resolve().parents


def git_info() -> dict:
    """Commit of the code, or null if the project is not a git repository."""
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=10)
    try:
        if not (ROOT / ".git").exists():
            return {"git_commit": None, "code_warning": "the project is not a git repository: the code version is not recorded"}
        commit = git("rev-parse", "HEAD").stdout.strip() or None
        dirty = bool(git("status", "--porcelain", "--untracked-files=no").stdout.strip())
        return {"git_commit": commit,
                "code_warning": "uncommitted code changes when the run card was written" if dirty else None}
    except Exception as e:  # noqa: BLE001 - git missing or broken: record it, do not fail the run
        return {"git_commit": None, "code_warning": f"could not read git state: {e}"}


def environment_info() -> dict:
    """The torch and transformers versions (null when not installed) and the GPU this process used
    (``torch.cuda.get_device_name(0)``; "cpu" when torch was not used or no GPU is available)."""
    def version(package):
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return None
    torch = sys.modules.get("torch")          # only a process that loaded a model has imported torch
    gpu = torch.cuda.get_device_name(0) if torch is not None and torch.cuda.is_available() else "cpu"
    return {"torch_version": version("torch"), "transformers_version": version("transformers"), "gpu": gpu}


def check_upstream(ref: str | Path, model: str | None, smoke: bool = False) -> Path:
    """The folder of an earlier run this run reads, after checking that it exists, is complete
    (``status: complete`` in its run.json) and was made with the same model (``model``: a models.yaml
    key; compared by model name, e.g. ``qwen/qwen3-32b`` and ``Qwen/Qwen3-32B`` are both qwen3-32b;
    None: any model). A smoke test (``smoke=True``) only warns about another model. Raises
    UpstreamError otherwise."""
    run_dir = resolve_run(ref)
    card = read_run_card(run_dir)
    problem = None
    if not run_dir.is_dir() or card is None:
        problem = f"upstream run {ref} does not exist ({run_dir})"
    elif card.get("status") != "complete":
        problem = f"upstream run {ref} is not complete (status: {card.get('status')!r})"
    elif model is not None and model_slug(str(card.get("model", ""))) != model_slug(model):
        msg = f"upstream run {ref} was made with {card.get('model')!r}, this run uses {model!r}"
        if not smoke:
            problem = msg
        else:
            print(f"WARNING: {msg} (smoke test: continuing)")
    if problem:
        print(f"WARNING: {problem}. Stopping.")
        raise UpstreamError(problem)
    if card.get("backend") == "openrouter":
        print(f"WARNING: upstream run {ref} comes from OpenRouter, not the original weights (see experiments.md)")
    return run_dir


# ── run card (run.json) ──────────────────────────────────────────────────────

def read_run_card(run_dir: str | Path) -> dict | None:
    f = Path(run_dir) / RUN_CARD
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def is_finished(run_dir: str | Path) -> bool:
    """True when the folder's run.json says ``status: complete``."""
    card = read_run_card(run_dir)
    return bool(card) and card.get("status") == "complete"


def check_not_finished(run_dir: str | Path) -> None:
    """Refuse to touch a finished run under data/runs/ (FinishedRunError): a run is written once.
    A copy outside data/runs/ (a test folder, a rebuild check) is not a run and may be rewritten."""
    if is_real_run(run_dir) and is_finished(run_dir):
        raise FinishedRunError(
            f"{run_ref(run_dir)} is complete: a finished run is never rewritten (data.md). "
            "New settings, papers or model: a new --tag. To check that the code still rebuilds a "
            "filter run's summaries: scripts/filter/summarize.py --run-dir <folder> --rebuild-check.")


def check_settings(run_dir: str | Path, settings: dict) -> None:
    """Refuse to continue a run folder that is finished, or whose stored settings differ."""
    check_not_finished(run_dir)
    card = read_run_card(run_dir)
    if not card or "settings" not in card:
        return
    old = card["settings"]
    diff = {k: (old.get(k), settings.get(k)) for k in sorted(set(old) | set(settings))
            if old.get(k) != settings.get(k)}
    if diff:
        lines = "\n".join(f"  {k}: this folder has {a!r}, you asked for {b!r}" for k, (a, b) in diff.items())
        raise RunConfigError(
            f"{run_dir} already holds a run with different settings:\n{lines}\n"
            "A run folder is never overwritten by another configuration. "
            "Use a new --tag (a new folder) for the new settings.")


def write_run_card(run_dir: str | Path, **fields) -> dict:
    """Create or update ``run.json``. Fields given here replace stored ones;
    everything else already in the file is kept. ``created`` is set once.
    A finished run under data/runs/ is refused (``check_not_finished``)."""
    run_dir = Path(run_dir)
    check_not_finished(run_dir)
    card = read_run_card(run_dir) or {}
    now = _dt.datetime.now().isoformat(timespec="seconds")
    card.setdefault("run_id", run_dir.name)
    card.setdefault("created", now)
    card.update(fields)
    card.setdefault("upstream_runs", [])
    card.update(git_info())
    card.update(environment_info())
    card["updated"] = now
    (run_dir / RUN_CARD).write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if is_real_run(run_dir):
        rebuild_index()
    return card


# ── data/INDEX.md ────────────────────────────────────────────────────────────

def rebuild_index() -> Path:
    """Write data/INDEX.md from every run.json under data/runs/: one row per run, sorted by date,
    stage and run id. Nothing is appended; the file is always rebuilt in full."""
    data, root = path("data"), runs_root()
    rows = []
    for card_file in sorted(root.rglob(RUN_CARD)) if root.is_dir() else []:
        run_dir = card_file.parent
        card = json.loads(card_file.read_text(encoding="utf-8"))
        stage = run_dir.relative_to(root).parts[0]
        rel = run_dir.relative_to(data).as_posix()
        result = str(card.get("one_line_result") or "(not summarised yet)").replace("|", "/")
        n_papers = card.get("n_papers")
        rows.append((str(card.get("date", "")), stage, run_dir.name,
                     f"| {card.get('date', '')} | {stage} | [{run_dir.name}]({rel}/) | {card.get('model', '')} | "
                     f"{'' if n_papers is None else n_papers} | {result} |"))
    index = data / INDEX_FILE
    index.write_text(INDEX_HEADER + "".join(r[-1] + "\n" for r in sorted(rows)), encoding="utf-8")
    return index
