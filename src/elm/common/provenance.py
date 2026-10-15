"""What made a run: the code version and the environment, recorded in every run.json by runs.write_run_card.

    git_info()          git_commit: the last commit that changed code (CODE_PATHS: src, scripts, config and the install files), a laptop commit
                        that is on GitHub; results commits never count (a sync may rebase them, which changes
                        their ids). code_warning: uncommitted changes to CODE_PATHS (results, data/INDEX.md and docs
                        change without changing how a run executes). In a cluster job also submitted_commit
                        ($ELM_COMMIT, the code commit submit.sh pinned the job to)
    output_changes()    the files between two code commits that can change what a run writes (changes_outputs:
                        Python under src/ and scripts/ except scripts/cluster/, base.yaml, models.yaml, the
                        prompts, the run's own experiment file); runs.check_code_commit refuses to continue a run
                        across such a change and allows any other (a README, another experiment, a cluster script)
    environment_info()  torch_version, transformers_version and the GPU this process used
    peak_memory_gb()    the most RAM this process has held so far (the figure Slurm's MaxRSS reports), for a job
                        log to say what the memory limit must cover
    SEGMENT_KEYS        the fields of one segment in run.json's ``segments`` list (runs.write_run_card appends a
                        segment, with its time, whenever one of them changes: a run continued on another GPU or
                        with other versions keeps the history instead of only the last segment's values)
"""

from __future__ import annotations

import os
import resource
import subprocess
import sys
from importlib import metadata

from .config import ROOT

COMMIT_ENV = "ELM_COMMIT"       # set by scripts/cluster/submit.sh: the commit the job was submitted from
SEGMENT_KEYS = ("git_commit", "submitted_commit", "torch_version", "transformers_version", "gpu")
# What counts as code: the files that change how a run executes. Docs, notes, tests and data/ do not, so a HANDOFF
# edit never blocks a run. scripts/cluster/env.sh holds the same list (ELM_CODE_PATHS) for job.sh and submit.sh.
CODE_PATHS = ("src", "scripts", "config", "pyproject.toml", "requirements.txt", "requirements-gpu.txt")
# Of those, what can change the rows a run writes (``changes_outputs``): besides the Python of the package and of
# the stage scripts, the settings, the model list and the prompts. scripts/cluster/ only submits, checks and
# publishes; READMEs, other experiment files and the install files leave the rows as they are.
OUTPUT_FILES = ("config/base.yaml", "config/models.yaml")
OUTPUT_FOLDERS = ("config/prompts/",)


def _git(*args: str) -> subprocess.CompletedProcess:
    """git in the project (GIT_OPTIONAL_LOCKS=0: a status here never blocks another job's commit in the same clone)."""
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=10,
                          env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})


def git_info() -> dict:
    """The code's commit, or null if the project is not a git repository (see the module docstring)."""
    submitted = {"submitted_commit": os.environ[COMMIT_ENV]} if os.environ.get(COMMIT_ENV) else {}
    try:
        if not (ROOT / ".git").exists():
            return {"git_commit": None, **submitted,
                    "code_warning": "the project is not a git repository: the code version is not recorded"}
        commit = _git("log", "-1", "--format=%H", "--", *CODE_PATHS).stdout.strip() or None
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS).stdout.strip())
        return {"git_commit": commit, **submitted,
                "code_warning": "uncommitted code changes when the run card was written" if dirty else None}
    except Exception as e:  # noqa: BLE001 - git missing or broken: record it, do not fail the run
        return {"git_commit": None, **submitted, "code_warning": f"could not read git state: {e}"}


def changes_outputs(file: str, experiment: str | None = None) -> bool:
    """True when a change of ``file`` (relative to the project) can change the rows a run writes: Python under
    src/ or under scripts/ but not scripts/cluster/, OUTPUT_FILES, a file in OUTPUT_FOLDERS, or the run's own
    experiment file ``experiment``."""
    python = file.endswith(".py") and (file.startswith("src/") or
                                       (file.startswith("scripts/") and not file.startswith("scripts/cluster/")))
    return python or file in OUTPUT_FILES or file.startswith(OUTPUT_FOLDERS) or (bool(experiment) and file == experiment)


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


def peak_memory_gb() -> float:
    """The peak resident memory of this process so far, in GB (``ru_maxrss``: kilobytes on Linux, bytes on
    macOS), the figure a job's log prints after a CPU-heavy step so the next ``--mem`` is chosen on a measurement."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2 ** 30 if sys.platform == "darwin" else peak / 2 ** 20
