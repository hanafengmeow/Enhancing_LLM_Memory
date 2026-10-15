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

A run is continued only by code that writes the same rows: ``check_code_commit`` refuses when a file that
can change them (provenance.output_changes) differs from the code commit run.json records; any other commit
starts a new segment: ``write_run_card`` keeps a ``segments`` list (code commit, torch and transformers
versions, GPU, time), with a new entry whenever one of them changes. One process writes a run at a time:
``check_settings`` and ``write_run_card`` hold a claim on it (common/claims.py) and refuse with
``RunClaimedError`` while another live process holds one.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path

from . import claims
from .config import ROOT, ConfigError, path, runs_dir
from .files import sha256_file, write_text_atomic
from .git_cli import tracked_files
from .provenance import COMMIT_ENV, SEGMENT_KEYS, environment_info, git_info, output_changes

RUN_CARD = "run.json"
INDEX_FILE = "INDEX.md"
NOT_IN_GIT_FILE = "not_in_git.txt"   # a run's files too big for git (common/publish.py writes it, check_upstream reads it)
NOT_IN_GIT_HEADER = ("# Files of this run that are not in git (GitHub refuses files over 100 MB). They are in the\n"
                     "# cluster's clone; runs.check_upstream refuses this run wherever one of them is missing.\n")
RUN_DATE_ENV = "ELM_RUN_DATE"   # set by scripts/cluster/submit.sh: every task of a job array continues the same run
JOB_RUNS_ENV = "ELM_JOB_RUNS"   # set by scripts/cluster/job.sh: a file listing the runs the job wrote (common/publish.py)
CLAIMS_FOLDER = ("cache", "claims")   # under data/: the claims on runs being written (git-ignored, never a result)
INDEX_HEADER = ("# Index of runs\n\n"
                "One row per run, oldest first. The run folder holds `run.json` (all settings) and a\n"
                "`README.md` that explains every file and column. Rebuilt in full from the run.json files\n"
                "by `src/elm/common/runs.py` whenever a run card is written; never edit it by hand.\n"
                "A run folder without a link is not in git: a run is committed only once it is complete,\n"
                "so it is still being written or waits in the clone that wrote it.\n\n"
                "| Date | Stage | Run folder | Model | Papers | Result in one line |\n"
                "|------|-------|------------|-------|--------|--------------------|\n")


class RunConfigError(RuntimeError):
    """The run folder already holds a run with different settings."""


class UpstreamError(RuntimeError):
    """An earlier run this run needs is missing, not complete, or made with another model."""


class FinishedRunError(RuntimeError):
    """The run folder holds a complete run: finished runs are never rewritten (data.md)."""


class RunClaimedError(RunConfigError):
    """Another live process is writing the run folder (common/claims.py)."""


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
    """The tag of a run without --tag: ``full`` (``limit`` None: every paper), or ``smoke<N>`` for a smoke
    test on N papers. A limit below 1 is refused (ConfigError): 0 must never mean "all papers"."""
    if limit is None:
        return "full"
    if int(limit) < 1:
        raise ConfigError(f"--limit must be at least 1 (got {limit}); leave it out for every paper")
    return f"smoke{int(limit)}"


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
    elif missing := [f for f in files_not_in_git(run_dir) if not (run_dir / f).exists()]:
        problem = (f"upstream run {ref} has files that are not in git (too big for GitHub) and are missing here: "
                   f"{', '.join(missing)}; copy them from the cluster's clone (docs/cluster.md e)")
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
            "New settings, papers or model: a new --tag. To check that the code still rebuilds a run's "
            "summaries, use its stage's rebuild check where it has one (the filter stage: "
            "scripts/filter/summarize.py --run-dir <folder> --rebuild-check).")


def check_settings(run_dir: str | Path, settings: dict, ignore=()) -> None:
    """Refuse to start or continue a run folder that is finished, whose stored settings differ (keys in
    ``ignore`` are not compared: e.g. the batch sizes of a run that has no result row yet, or the model
    identity before the model is loaded), whose code changed in a way that can change its rows
    (``check_code_commit``), or that another live process is writing (``claim_run``); then hold its claim."""
    check_not_finished(run_dir)
    card = read_run_card(run_dir) or {}
    check_code_commit(run_dir, card)
    diff = settings_diff(card["settings"], settings, ignore) if "settings" in card else {}
    if diff:
        lines = "\n".join(f"  {k}: this folder has {a!r}, you asked for {b!r}" for k, (a, b) in diff.items())
        raise RunConfigError(
            f"{run_dir} already holds a run with different settings:\n{lines}\n"
            "A run folder is never overwritten by another configuration. "
            "Use a new --tag (a new folder) for the new settings.")
    claim_run(run_dir)


def check_code_commit(run_dir: str | Path, card: dict | None = None) -> None:
    """Refuse (RunConfigError) to continue a run when a file that can change its rows (provenance
    ``output_changes``: Python under src/ and scripts/ but not scripts/cluster/, base.yaml, models.yaml, the
    prompts, the run's experiment file) differs between a commit its run.json records (``git_commit``, each
    segment's) and the current one; any other change is allowed. A commit git cannot compare is refused; an
    unknown current commit is refused inside a cluster job (ELM_COMMIT set: git failed there), else allowed."""
    card = (read_run_card(run_dir) if card is None else card) or {}
    info = git_info()
    now = info.get("git_commit")
    if not now:
        if os.environ.get(COMMIT_ENV):
            raise RunConfigError(f"the code version cannot be read ({info.get('code_warning')}), so {run_ref(run_dir)} "
                                 "is not written: inside a cluster job a run is written only by a known code version. "
                                 "Submit the job again.")
        return
    recorded = [*(s.get("git_commit") for s in card.get("segments") or []), card.get("git_commit")]   # oldest first
    experiment = (card.get("experiment") or {}).get("file")
    for old in dict.fromkeys(c for c in recorded if c and c != now):
        start = f"{run_ref(run_dir)} was written by the code of commit {old[:9]}, but the code is now at commit {now[:9]}"
        try:
            changed = output_changes(old, now, experiment)
        except RuntimeError as e:
            raise RunConfigError(f"{start}, and git cannot compare the two ({e}). Use a new --tag for a run with "
                                 f"this code, or continue this run from a checkout of {old[:9]}.") from None
        if changed:
            raise RunConfigError(
                f"{start}, and files that can change its rows differ: {', '.join(changed[:10])}"
                f"{' ...' if len(changed) > 10 else ''}. A run is continued only by code that writes the same rows "
                f"(run.json records each code version). Use a new --tag for a run with this code, or continue this "
                f"run from a checkout of {old[:9]}.")


def claim_run(run_dir: str | Path) -> None:
    """Hold this process's claim on a run under data/runs/ (common/claims.py: the file
    data/cache/claims/<ref>.claim.json, released when the process exits); RunClaimedError while another live
    process holds it. A folder outside data/runs/ (a test folder, a rebuild check) needs none."""
    if not is_real_run(run_dir):
        return
    ref = run_ref(run_dir)
    try:
        claims.claim(path("data").joinpath(*CLAIMS_FOLDER, ref + claims.SUFFIX), ref)
    except claims.ClaimError as e:
        raise RunClaimedError(str(e)) from None


def settings_diff(old: dict, new: dict, ignore=()) -> dict:
    """``{key: (stored value, asked value)}`` for every top-level key whose values differ (``ignore`` left out)."""
    return {k: (old.get(k), new.get(k)) for k in sorted(set(old) | set(new)) if k not in ignore and old.get(k) != new.get(k)}


def write_run_card(run_dir: str | Path, **fields) -> dict:
    """Create or update ``run.json``. Fields given here replace stored ones;
    everything else already in the file is kept. ``created`` is set once. The provenance (code
    commit, versions, GPU) is the current process's; ``segments`` keeps one entry per change of it.
    A finished run under data/runs/ is refused (``check_not_finished``), and so is a run another live
    process writes (``claim_run``: this process holds the claim from here on)."""
    run_dir = Path(run_dir)
    check_not_finished(run_dir)
    claim_run(run_dir)
    card = read_run_card(run_dir) or {}
    now = _dt.datetime.now().isoformat(timespec="seconds")
    card.setdefault("run_id", run_dir.name)
    card.setdefault("created", now)
    card.update(fields)
    card.setdefault("upstream_runs", [])
    prov = {**git_info(), **environment_info()}
    card["segments"] = segments_with(card, prov, now)
    card.update(prov)
    card["updated"] = now
    write_text_atomic(run_dir / RUN_CARD, json.dumps(card, indent=2, ensure_ascii=False) + "\n")
    if is_real_run(run_dir):
        rebuild_index()
        note_job_run(run_dir)
    return card


def segments_with(card: dict, prov: dict, now: str) -> list[dict]:
    """``card``'s ``segments`` plus the current provenance (SEGMENT_KEYS and ``time``) when it differs
    from the last entry. A card written before segments existed starts with its stored provenance."""
    segments = list(card.get("segments") or [])
    if not segments and "git_commit" in card:
        segments.append({**{k: card.get(k) for k in SEGMENT_KEYS}, "time": card.get("updated")})
    current = {k: prov.get(k) for k in SEGMENT_KEYS}
    if not segments or {k: segments[-1].get(k) for k in SEGMENT_KEYS} != current:
        segments.append({**current, "time": now})
    return segments


def note_job_run(run_dir: str | Path) -> None:
    """Inside a cluster job ($ELM_JOB_RUNS set by job.sh): add the run's reference to that file, once, so
    the job commits exactly the runs it wrote (common/publish.py)."""
    target = os.environ.get(JOB_RUNS_ENV)
    if not target:
        return
    ref, f = run_ref(run_dir), Path(target)
    known = f.read_text(encoding="utf-8").split() if f.exists() else []
    if ref not in known:
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a", encoding="utf-8") as out:
            out.write(ref + "\n")


# ── data/INDEX.md ────────────────────────────────────────────────────────────

def rebuild_index() -> Path:
    """Write data/INDEX.md from every run.json under data/runs/: one row per run, sorted by date,
    stage and run id. Nothing is appended; the file is always rebuilt in full. A run whose run.json is not
    in git's index (being written, or finished and not committed yet) gets no link, since its folder is not
    on GitHub, and says so with its status; publish stages a run before it rebuilds the index, so the
    committed copy links every run it holds. Outside a git repository every run is linked."""
    data, root = path("data"), runs_root()
    tracked = tracked_files(data, root.relative_to(data).as_posix()) if root.is_dir() else None
    rows = []
    for card_file in sorted(root.rglob(RUN_CARD)) if root.is_dir() else []:
        run_dir = card_file.parent
        card = json.loads(card_file.read_text(encoding="utf-8"))
        stage = run_dir.relative_to(root).parts[0]
        rel = run_dir.relative_to(data).as_posix()
        result = str(card.get("one_line_result") or "(not summarised yet)").replace("|", "/")
        n_papers = card.get("n_papers")
        in_git = tracked is None or card_file.relative_to(data).as_posix() in tracked
        folder = f"[{run_dir.name}]({rel}/)" if in_git else f"{run_dir.name} (not in git; status {card.get('status')})"
        rows.append((str(card.get("date", "")), stage, run_dir.name,
                     f"| {card.get('date', '')} | {stage} | {folder} | {card.get('model', '')} | "
                     f"{'' if n_papers is None else n_papers} | {result} |"))
    index = data / INDEX_FILE
    write_text_atomic(index, INDEX_HEADER + "".join(r[-1] + "\n" for r in sorted(rows)))
    return index


def files_not_in_git(run_dir: str | Path) -> dict[str, str]:
    """``{file relative to the run folder: bytes}`` of the run's not_in_git.txt (empty without one)."""
    f = Path(run_dir) / NOT_IN_GIT_FILE
    lines = f.read_text(encoding="utf-8").splitlines() if f.exists() else []
    return dict((ln.split("\t") + [""])[:2] for ln in lines if ln.strip() and not ln.startswith("#"))


def write_not_in_git(run_dir: str | Path, entries: list[tuple[str, int]]) -> Path:
    """Add (file relative to the run folder, bytes) entries to the run's not_in_git.txt; returns the file."""
    f = Path(run_dir) / NOT_IN_GIT_FILE
    known = {**files_not_in_git(run_dir), **{name: str(n) for name, n in entries}}
    write_text_atomic(f, NOT_IN_GIT_HEADER + "".join(f"{k}\t{v}\n" for k, v in sorted(known.items())))
    return f
