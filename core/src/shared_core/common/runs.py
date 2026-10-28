"""Run folders: one folder per run, the same way for every stage (the layout: common/config.py and .claude/rules/data.md).

Run id = ``<date>_<model>_<tag>``, for example ``2026-10-05_qwen3-32b_full``. The same date, model and tag give the
same folder, so running the same command again continues the run. A run folder is never reused for a different
configuration: ``check_settings`` refuses, and the user picks a new tag.

A run is named elsewhere by its reference ``<stage>/<run id>`` (vectors: ``vectors/<method>/<run id>``), never by a
path; ``resolve_run`` finds the folder and upstream.check_upstream checks it before a stage uses it. No index is written
(an experiment's runs are its folder's data/runs/).

A finished run (``status: complete`` in the run.json of a folder under data/runs/) is never rewritten: ``check_settings``
and ``write_run_card`` refuse with ``FinishedRunError``. A copy of its files outside data/runs/ (a test folder, the
``--rebuild-check`` of scripts/filter/summarize.py) can be rebuilt freely, to check the code against the stored result.

A run is continued only by code that writes the same rows: ``check_code_commit`` refuses when a file that can change them
(provenance.output_changes) differs from the code commit run.json records, unless the user accepts that change
(``--accept-code-change REASON``, e.g. a CPU tail recomputed from complete tensors): recorded in run.json
``code_changes_accepted`` (provenance.acceptance), the pair of commits passes every later check. Any other commit starts a
new segment: ``write_run_card`` keeps a ``segments`` list (code commit, torch and transformers versions, GPU, time), with
a new entry whenever one of them changes. One process writes a run at a time: ``check_settings`` and ``write_run_card``
hold a claim on it (common/claims.py) and refuse with ``RunClaimedError`` while another live process holds one.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path

from . import claims
from .config import REPO, ConfigError, data_root, path, runs_dir
from .files import sha256_file, write_text_atomic
from .provenance import ACCEPTED_FIELD, COMMIT_ENV, acceptance, environment_info, git_info, is_accepted, output_changes, segments_with

RUN_CARD = "run.json"
STARTED, PARTIAL, COMPLETE = "started", "partial", "complete"   # run.json status: being written, stopped short, never rewritten
RUN_DATE_ENV = "ELM_RUN_DATE"   # set by scripts/cluster/submit.sh: every task of a job array continues the same run
JOB_RUNS_ENV = "ELM_JOB_RUNS"   # set by scripts/cluster/job.sh: a file listing the runs the job wrote (common/git/publish.py)
CLAIMS_FOLDER = ("cache", "claims")   # under data/: the claims on runs being written (git-ignored, never a result)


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
    """``{"file": path relative to the repository, "sha256": ...}`` for run.json (<experiment>/data/inputs/x.csv; data:
    to data_root().parent, the clone; code: to REPO, the job's snapshot), the same on the laptop and in a job."""
    file = Path(file)
    base = next((b for b in (data_root().parent, REPO) if b in file.resolve().parents), None)
    return {"file": str(file.resolve().relative_to(base)) if base else str(file), "sha256": sha256_file(file)}


def experiment_entry(experiment: str | Path | None) -> dict:
    """``{"experiment": {"file", "sha256"}}`` for run.json when the run came from an experiment file, else {}; a
    relative path is the repository's, the form provenance.changes_outputs compares with."""
    if not experiment:
        return {}
    p = Path(experiment)
    return {"experiment": file_entry(p if p.is_absolute() else REPO / p)}


def model_slug(model: str) -> str:
    """``"qwen/qwen3-32b"`` or ``"Qwen/Qwen3-32B"`` -> ``"qwen3-32b"``."""
    return model.split("/")[-1].lower().replace("_", "-")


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
    for candidate in (under_runs, p.resolve(), data_root() / p):
        if candidate.is_dir():
            return candidate
    return under_runs


def runs_root() -> Path:
    """data/runs/"""
    return path("data") / "runs"


def is_real_run(run_dir: str | Path) -> bool:
    """True for a folder under data/runs/ (not a test folder or a temporary copy)."""
    return runs_root().resolve() in Path(run_dir).resolve().parents


# ── run card (run.json) ──────────────────────────────────────────────────────

def read_run_card(run_dir: str | Path) -> dict | None:
    f = Path(run_dir) / RUN_CARD
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def is_finished(run_dir: str | Path) -> bool:
    """True when the folder's run.json says ``status: complete``."""
    card = read_run_card(run_dir)
    return bool(card) and card.get("status") == COMPLETE


def check_not_finished(run_dir: str | Path) -> None:
    """Refuse to touch a finished run under data/runs/ (FinishedRunError): a run is written once.
    A copy outside data/runs/ (a test folder, a rebuild check) is not a run and may be rewritten."""
    if is_real_run(run_dir) and is_finished(run_dir):
        raise FinishedRunError(f"{run_ref(run_dir)} is complete: a finished run is never rewritten (data.md). New settings, "
                               "papers or model: a new --tag. To check that the code still rebuilds a run's summaries, use its "
                               "stage's rebuild check where it has one (the filter stage: scripts/filter/summarize.py --run-dir "
                               "<folder> --rebuild-check).")


def check_settings(run_dir: str | Path, settings: dict, ignore=(), accept_code_change: str | None = None, recorded_as=None) -> None:
    """Refuse to start or continue a run folder that is finished, whose stored settings differ (keys in ``ignore`` are
    not compared: e.g. the batch sizes of a run that has no result row yet, or the model identity before the model is
    loaded; ``recorded_as`` reads the stored ones with today's names, e.g. the group names of 2026-10-18), whose code
    changed in a way that can change its rows (``check_code_commit``; ``accept_code_change``: the user's reason to
    continue anyway, recorded in run.json), or that another live process is writing (``claim_run``); then hold its claim."""
    check_not_finished(run_dir)
    card = read_run_card(run_dir) or {}
    accepted = check_code_commit(run_dir, card, accept_code_change)
    diff = settings_diff((recorded_as or dict)(card["settings"]), settings, ignore) if "settings" in card else {}
    if diff:
        lines = "\n".join(f"  {k}: this folder has {a!r}, you asked for {b!r}" for k, (a, b) in diff.items())
        raise RunConfigError(f"{run_dir} already holds a run with different settings:\n{lines}\nA run folder is never overwritten "
                             "by another configuration. Use a new --tag (a new folder) for the new settings.")
    claim_run(run_dir)
    if accepted:                        # the user's decision is recorded before anything else is written
        write_run_card(run_dir, **{ACCEPTED_FIELD: [*(card.get(ACCEPTED_FIELD) or []), *accepted]})
        print("\n".join(f"[runs] {run_ref(run_dir)}: code change {a['from'][:9]} -> {a['to'][:9]} accepted ({', '.join(a['files'])}); "
                        f"reason: {a['reason']} (run.json {ACCEPTED_FIELD})" for a in accepted))


def check_code_commit(run_dir: str | Path, card: dict | None = None, accept: str | None = None) -> list[dict]:
    """Refuse (RunConfigError) to continue a run when a file that can change its rows (provenance ``output_changes``:
    Python under core/src/, <experiment>/src/ and <experiment>/scripts/, any file under core/config/ or
    <experiment>/config/, the run's experiment file) differs between a commit its run.json records (``git_commit``, each segment's) and the current one; any other
    change is allowed, and so is one the card records as accepted (provenance.is_accepted). With ``accept`` (the user's
    reason, ``--accept-code-change``) such a change is returned as new acceptance entries (provenance.acceptance) for the
    caller to record instead; ``[]`` otherwise. A commit git cannot compare is refused (its files are unknown, so no
    acceptance covers it); an unknown current commit is refused inside a cluster job (ELM_COMMIT set: git failed there), else
    allowed."""
    card = (read_run_card(run_dir) if card is None else card) or {}
    info = git_info()
    now = info.get("git_commit")
    if not now:
        if os.environ.get(COMMIT_ENV):
            raise RunConfigError(f"the code version cannot be read ({info.get('code_warning')}), so {run_ref(run_dir)} is not "
                                 "written: inside a cluster job a run is written only by a known code version. Submit the job again.")
        return []
    recorded = [*(s.get("git_commit") for s in card.get("segments") or []), card.get("git_commit")]   # oldest first
    experiment = (card.get("experiment") or {}).get("file")
    new = []
    for old in dict.fromkeys(c for c in recorded if c and c != now and not is_accepted(card, c, now)):
        start = f"{run_ref(run_dir)} was written by the code of commit {old[:9]}, but the code is now at commit {now[:9]}"
        try:
            changed = output_changes(old, now, experiment)
        except RuntimeError as e:
            raise RunConfigError(f"{start}, and git cannot compare the two ({e}). Use a new --tag for a run with "
                                 f"this code, or continue this run from a checkout of {old[:9]}.") from None
        if changed and accept:
            new.append(acceptance(old, now, changed, accept))
        elif changed:
            raise RunConfigError(
                f"{start}, and files that can change its rows differ: {', '.join(changed[:10])}"
                f"{' ...' if len(changed) > 10 else ''}. A run is continued only by code that writes the same rows "
                f"(run.json records each code version). Use a new --tag for a run with this code, or continue this "
                f"run from a checkout of {old[:9]}; or, when these files cannot change the rows this run holds (its GPU "
                f"tensors complete, only a CPU tail recomputed), --accept-code-change REASON: recorded in run.json and the README.")
    return new


def claim_run(run_dir: str | Path) -> None:
    """Hold this process's claim on a run under data/runs/ (common/claims.py: the file data/cache/claims/<ref>.claim.json,
    released when the process exits); RunClaimedError while another live process holds it. A folder outside
    data/runs/ (a test folder, a rebuild check) needs none."""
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


def finished_with_settings(run_dir: str | Path, settings: dict, ignore=(), recorded_as=None) -> bool:
    """True when the folder holds a complete run with these settings (the same command again: nothing to do), else False;
    RunConfigError for a complete run with other settings (``ignore``, ``recorded_as``: as in ``check_settings``)."""
    diff = settings_diff((recorded_as or dict)((read_run_card(run_dir) or {}).get("settings") or {}), settings, ignore)
    if diff and is_finished(run_dir):
        raise RunConfigError(f"{run_ref(run_dir)} is a complete run with other settings ({', '.join(diff)}): a finished run "
                             "is never rewritten; use a new --tag.")
    return is_finished(run_dir)


def write_run_card(run_dir: str | Path, **fields) -> dict:
    """Create or update ``run.json``. Fields given here replace stored ones; everything else already in the file is
    kept. ``created`` is set once. The provenance (code commit, versions, GPU) is the current process's; ``segments``
    keeps one entry per change of it. A finished run under data/runs/ is refused (``check_not_finished``), and so is a
    run another live process writes (``claim_run``: this process holds the claim from here on)."""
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
        note_job_run(run_dir)
    return card


def note_job_run(run_dir: str | Path) -> None:
    """Inside a cluster job ($ELM_JOB_RUNS set by job.sh): add the run's reference to that file, once, so
    the job commits exactly the runs it wrote (common/git/publish.py)."""
    target = os.environ.get(JOB_RUNS_ENV)
    if not target:
        return
    ref, f = run_ref(run_dir), Path(target)
    known = f.read_text(encoding="utf-8").split() if f.exists() else []
    if ref not in known:
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a", encoding="utf-8") as out:
            out.write(ref + "\n")
