"""Shared by the tests of shared_core.common: a temporary folder next to the tests (``tmp``) and throwaway git
repositories (``sh``, ``git_repo``) for the code-commit and publish checks, and the publish tests' three clones
(``repos``: a bare "GitHub" remote, a "laptop" and a "cluster") with their helpers. The clones hold the core's test
experiment, whose runs live at <EXP>/data/runs/, next to a CAA data/INDEX.md (another folder's results)."""

import json
import subprocess
import tempfile
from pathlib import Path

import pytest

EXP = "core_test_experiment"          # the experiment the core's conftest names and registers
RUNS = f"{EXP}/data/runs"             # its run folders, relative to the repository
CAA_INDEX = "data/INDEX.md"           # CAA's runs index: results of another folder, never this experiment's


@pytest.fixture()
def tmp():
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix=".tmp_runs_") as d:
        yield Path(d)


def sh(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def git_repo(folder):
    """A throwaway repository with an identity (no global configuration needed)."""
    folder.mkdir(parents=True, exist_ok=True)
    sh(folder, "init", "-q", "-b", "main")
    sh(folder, "config", "user.name", "T")
    sh(folder, "config", "user.email", "t@example.com")
    return folder


def identity(repo):
    sh(repo, "config", "user.name", "Test User")
    sh(repo, "config", "user.email", "test@example.com")


def write_run(repo, ref, status="complete", files=None):
    d = repo / RUNS / ref
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps({"run_id": d.name, "status": status}), encoding="utf-8")
    for name, text in (files or {"results.jsonl": f"{ref}\n"}).items():
        (d / name).write_text(text, encoding="utf-8")
    return d


@pytest.fixture()
def repos(tmp_dir):
    remote, laptop, cluster = tmp_dir / "github.git", tmp_dir / "laptop", tmp_dir / "cluster"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(laptop)], check=True)
    identity(laptop)
    (laptop / "src").mkdir()
    (laptop / "src" / "code.py").write_text("VERSION = 1\n", encoding="utf-8")
    (laptop / ".gitignore").write_text(f"{RUNS}/**/diffs_*.pt\n", encoding="utf-8")
    write_run(laptop, "filter/2026-10-05_m_full")
    (laptop / CAA_INDEX).parent.mkdir(parents=True)
    (laptop / CAA_INDEX).write_text("# runs\n", encoding="utf-8")
    sh(laptop, "add", "-A")
    sh(laptop, "commit", "-q", "-m", "start")
    sh(laptop, "remote", "add", "origin", str(remote))
    sh(laptop, "push", "-q", "origin", "main")
    subprocess.run(["git", "clone", "-q", str(remote), str(cluster)], check=True)
    identity(cluster)
    return remote, laptop, cluster


def remote_files(remote):
    return set(sh(remote, "ls-tree", "-r", "--name-only", "main").splitlines())
