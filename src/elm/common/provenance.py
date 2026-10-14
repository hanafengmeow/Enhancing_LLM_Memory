"""What made a run: the code version and the environment, recorded in every run.json by runs.write_run_card.

    git_info()          git_commit: the last commit that changed code (CODE_PATHS: src, scripts, config and the install files), a laptop commit
                        that is on GitHub; results commits never count (a sync may rebase them, which changes
                        their ids). code_warning: uncommitted changes to CODE_PATHS (results, data/INDEX.md and docs
                        change without changing how a run executes). In a cluster job also submitted_commit
                        ($ELM_COMMIT, the code commit submit.sh pinned the job to)
    environment_info()  torch_version, transformers_version and the GPU this process used
    SEGMENT_KEYS        the fields of one segment in run.json's ``segments`` list (runs.write_run_card appends a
                        segment, with its time, whenever one of them changes: a run continued on another GPU or
                        with other versions keeps the history instead of only the last segment's values)
"""

from __future__ import annotations

import os
import subprocess
import sys
from importlib import metadata

from .config import ROOT

COMMIT_ENV = "ELM_COMMIT"       # set by scripts/cluster/submit.sh: the commit the job was submitted from
SEGMENT_KEYS = ("git_commit", "submitted_commit", "torch_version", "transformers_version", "gpu")
# What counts as code: the files that change how a run executes. Docs, notes, tests and data/ do not, so a HANDOFF
# edit never blocks a run. scripts/cluster/env.sh holds the same list (ELM_CODE_PATHS) for job.sh and submit.sh.
CODE_PATHS = ("src", "scripts", "config", "pyproject.toml", "requirements.txt", "requirements-gpu.txt")


def git_info() -> dict:
    """The code's commit, or null if the project is not a git repository (see the module docstring)."""
    def git(*args):   # GIT_OPTIONAL_LOCKS=0: a status here never blocks another job's commit in the same clone
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=10,
                              env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    submitted = {"submitted_commit": os.environ[COMMIT_ENV]} if os.environ.get(COMMIT_ENV) else {}
    try:
        if not (ROOT / ".git").exists():
            return {"git_commit": None, **submitted,
                    "code_warning": "the project is not a git repository: the code version is not recorded"}
        commit = git("log", "-1", "--format=%H", "--", *CODE_PATHS).stdout.strip() or None
        dirty = bool(git("status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS).stdout.strip())
        return {"git_commit": commit, **submitted,
                "code_warning": "uncommitted code changes when the run card was written" if dirty else None}
    except Exception as e:  # noqa: BLE001 - git missing or broken: record it, do not fail the run
        return {"git_commit": None, **submitted, "code_warning": f"could not read git state: {e}"}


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
