"""What made a run: the code version and the environment, recorded in every run.json by runs.write_run_card.

    git_info()          git_commit: the last commit that changed code (code_paths(): core/, experiments.txt and the
                        current experiment's folder, each without its data/), a laptop commit that is on GitHub;
                        results commits never count (a sync may rebase them, which changes their ids). code_warning:
                        uncommitted changes to code_paths() (results change without changing how a run executes).
                        In a cluster job also submitted_commit ($ELM_COMMIT, the code commit submit.sh pinned the job
                        to). Without a named experiment (config.use_experiment) it raises ConfigError
    output_changes()    the files between two code commits that can change what a run writes (changes_outputs:
                        Python under core/src/, <experiment>/src/ and <experiment>/scripts/, any file under
                        core/config/ or <experiment>/config/, the run's own experiment file); runs.check_code_commit
                        refuses to continue a run across such a change and allows any other (a README, CAA's code,
                        another experiment, a cluster script)
    acceptance()        one entry of run.json's ``code_changes_accepted`` (ACCEPTED_FIELD): the user's explicit decision
                        (``--accept-code-change REASON``) that the files differing between two code commits cannot
                        change the rows a run holds (2026-10-15: the vectors runs a and c_mid, whose GPU tensors were
                        complete when their CPU tail was OOM-killed, finished at a later commit). ``is_accepted`` tells
                        whether a pair of commits is recorded there; ``code_changes_lines`` states the entries in a README
    environment_info()  torch_version, transformers_version and the GPUs this process used (``cards``)
    peak_memory_gb()    the most RAM this process has held so far (the figure Slurm's MaxRSS reports), for a job
                        log to say what the memory limit must cover
    SEGMENT_KEYS        the fields of one segment in run.json's ``segments`` list (``segments_with``: runs.write_run_card
                        appends a segment, with its time, whenever one of them changes: a run continued on another GPU
                        or with other versions keeps the history instead of only the last segment's values)
"""

from __future__ import annotations

import datetime as _dt
import os
import resource
import subprocess
import sys
from importlib import metadata

from .config import REPO, ConfigError, experiment

COMMIT_ENV = "ELM_COMMIT"       # set by scripts/cluster/submit.sh: the commit the job was submitted from
SEGMENT_KEYS = ("git_commit", "submitted_commit", "torch_version", "transformers_version", "gpu")
# What counts as code (code_paths): core/, the registry and the current experiment's folder, each without its data/,
# so a results commit or a root doc (HANDOFF.md) never moves git_commit. scripts/cluster/env.sh's elm_job_code_paths
# gives an experiment's job the same list (tests/scripts/cluster/test_env.py), and ELM_CODE_PATHS contains it.
def code_paths() -> tuple[str, ...]:
    """What counts as code for a run of the current experiment (config.experiment(), which use_experiment checked
    against the registry): the core and that folder, their data/ left out."""
    name = experiment()
    return ("core", ":(exclude)core/data", "experiments.txt", name, f":(exclude){name}/data")


ACCEPTED_FIELD = "code_changes_accepted"     # run.json: the list of ``acceptance`` entries, appended per acceptance


DIRTY_WARNING = "uncommitted code changes when the run card was written"   # git_info's code_warning for a dirty tree
# How long one git call may take. 10 s was too short: 4 shards starting at once on the cluster's shared filesystem made
# one shard's `git status` on its snapshot time out (starts_choice shard 2, hq 105, 2026-11-25; gpu_log 998cdf2). A call
# that still times out is recorded (git_info's code_warning), and a cluster job then refuses to write the run.
GIT_TIMEOUT_S = 60


def _git(*args: str) -> subprocess.CompletedProcess:
    """git in the project (GIT_OPTIONAL_LOCKS=0: a status here never blocks another job's commit in the same clone)."""
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=GIT_TIMEOUT_S,
                          env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})


def git_info() -> dict:
    """The code's commit, or null if the project is not a git repository (see the module docstring)."""
    submitted = {"submitted_commit": os.environ[COMMIT_ENV]} if os.environ.get(COMMIT_ENV) else {}
    paths = code_paths()                 # outside the try: no named experiment is an error, not a git problem
    try:
        if not (REPO / ".git").exists():
            return {"git_commit": None, **submitted,
                    "code_warning": "the project is not a git repository: the code version is not recorded"}
        commit = _git("log", "-1", "--format=%H", "--", *paths).stdout.strip() or None
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no", "--", *paths).stdout.strip())
        return {"git_commit": commit, **submitted,
                "code_warning": DIRTY_WARNING if dirty else None}
    except Exception as e:  # noqa: BLE001 - git missing or broken: record it, do not fail the run
        return {"git_commit": None, **submitted, "code_warning": f"could not read git state: {e}"}


def changes_outputs(file: str, experiment_file: str | None = None) -> bool:
    """True when a change of ``file`` (relative to the repository) can change the rows a run of the current experiment
    writes: Python under core/src/, <experiment>/src/ or <experiment>/scripts/, any file under core/config/ or
    <experiment>/config/ (settings, models, prompts), or the run's own experiment file."""
    name = experiment()
    python = file.endswith(".py") and file.startswith(("core/src/", f"{name}/src/", f"{name}/scripts/"))
    return python or file.startswith(("core/config/", f"{name}/config/")) or (bool(experiment_file) and file == experiment_file)


def output_changes(old: str, new: str, experiment: str | None = None) -> list[str]:
    """The files that differ between commits ``old`` and ``new`` and can change a run's rows (``changes_outputs``;
    a rename counts under both names). Raises RuntimeError when git cannot compare the two (a commit this clone
    does not have, git missing or timing out)."""
    try:
        p = _git("diff", "--name-only", "--no-renames", "-z", old, new, "--")
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(str(e)) from None
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip() or f"git diff exited with {p.returncode}")
    return sorted(f for f in p.stdout.split("\0") if f and changes_outputs(f, experiment))


def acceptance(old: str, new: str, files: list[str], reason: str) -> dict:
    """The record of one accepted code change: the run was written by commit ``old``, the code is at ``new``, the
    ``files`` between them could change its rows in general, and the user's ``reason`` says why they cannot here
    (e.g. "the GPU tensors are complete; the tail recomputes the vectors and checks from them"), with the date."""
    reason = (reason or "").strip()
    if not reason:
        raise ConfigError("--accept-code-change needs a reason: why the changed files cannot change this run's rows")
    return {"from": old, "to": new, "files": list(files), "reason": reason,
            "date": _dt.datetime.now().isoformat(timespec="seconds")}


def is_accepted(card: dict, old: str, new: str) -> bool:
    """True when the run card records an acceptance of the change from commit ``old`` to commit ``new``."""
    return any(a.get("from") == old and a.get("to") == new for a in card.get(ACCEPTED_FIELD) or [])


def code_changes_lines(card: dict) -> list[str]:
    """Markdown lines for a run's README stating each accepted code change (``[]`` when none): the commits, the
    files that differed and the reason, so a reader of the run knows which segments ran on other code and why."""
    entries = card.get(ACCEPTED_FIELD) or []
    if not entries:
        return []
    lines = ["## Code changes accepted", "",
             "This run was continued across code commits whose differing files can change a run's rows in general; the user "
             "accepted each one with `--accept-code-change` (run.json `code_changes_accepted`, the same order):", ""]
    for a in entries:
        lines.append(f"- {a.get('date')}: commit `{(a.get('from') or '')[:9]}` -> `{(a.get('to') or '')[:9]}`, files "
                     f"{', '.join(f'`{f}`' for f in a.get('files') or [])}; reason: {a.get('reason')}")
    return lines + [""]


def cards(names: list[str]) -> str:
    """The ``gpu`` field for the cards a process sees, in their order: "cpu" for none, the name for one (as before),
    "<n> x <name>" for n cards of one kind, the names joined by ", " otherwise (code review, 2026-12-16: a run on 2
    cards recorded only card 0's name and read as one H200)."""
    if not names:
        return "cpu"
    if len(set(names)) == 1:
        return names[0] if len(names) == 1 else f"{len(names)} x {names[0]}"
    return ", ".join(names)


def environment_info() -> dict:
    """The torch and transformers versions (null when not installed) and the GPUs this process used: ``cards`` of
    every card it sees (``torch.cuda.device_count``, the cards Slurm or HyperQueue gave the job; "cpu" when torch was
    not used or no GPU is available). A change of the card count between segments starts a new segment."""
    def version(package):
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return None
    torch = sys.modules.get("torch")          # only a process that loaded a model has imported torch
    names = ([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
             if torch is not None and torch.cuda.is_available() else [])
    return {"torch_version": version("torch"), "transformers_version": version("transformers"), "gpu": cards(names)}


def segments_with(card: dict, prov: dict, now: str) -> list[dict]:
    """``card``'s ``segments`` plus the current provenance ``prov`` (SEGMENT_KEYS and ``time``) when it differs
    from the last entry. A card written before segments existed starts with its stored provenance."""
    segments = list(card.get("segments") or [])
    if not segments and "git_commit" in card:
        segments.append({**{k: card.get(k) for k in SEGMENT_KEYS}, "time": card.get("updated")})
    current = {k: prov.get(k) for k in SEGMENT_KEYS}
    if not segments or {k: segments[-1].get(k) for k in SEGMENT_KEYS} != current:
        segments.append({**current, "time": now})
    return segments


def peak_memory_gb() -> float:
    """The peak resident memory of this process so far, in GB (``ru_maxrss``: kilobytes on Linux, bytes on
    macOS), the figure a job's log prints after a CPU-heavy step so the next ``--mem`` is chosen on a measurement."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2 ** 30 if sys.platform == "darwin" else peak / 2 ** 20
