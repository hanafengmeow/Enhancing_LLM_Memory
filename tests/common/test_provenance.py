"""What made a run: the code version and the environment (elm.common.provenance)."""

import tempfile
from pathlib import Path

import pytest

from elm.common import provenance


@pytest.fixture()
def tmp():
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix=".tmp_prov_") as d:
        yield Path(d)


def test_code_warning_counts_code_changes_only(tmp, monkeypatch):
    import subprocess

    def git(*args):
        subprocess.run(["git", "-C", str(tmp), *args], check=True, capture_output=True)
    git("init", "-q", "-b", "main")
    git("config", "user.name", "T")
    git("config", "user.email", "t@example.com")
    (tmp / "data").mkdir()
    (tmp / "data" / "INDEX.md").write_text("one\n", encoding="utf-8")
    (tmp / "src").mkdir()
    (tmp / "src" / "code.py").write_text("A = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "x")
    monkeypatch.setattr(provenance, "ROOT", tmp)
    monkeypatch.delenv(provenance.COMMIT_ENV, raising=False)
    (tmp / "data" / "INDEX.md").write_text("two\n", encoding="utf-8")      # results change during every run
    info = provenance.git_info()
    assert info["code_warning"] is None and len(info["git_commit"]) == 40 and "submitted_commit" not in info
    (tmp / "src" / "code.py").write_text("A = 2\n", encoding="utf-8")
    monkeypatch.setenv(provenance.COMMIT_ENV, "abc123")
    info = provenance.git_info()
    assert info["code_warning"] == "uncommitted code changes when the run card was written"
    assert info["submitted_commit"] == "abc123"                         # a cluster job: the commit it was submitted from


def test_environment_info_names_the_versions_and_the_device():
    info = provenance.environment_info()
    assert info["transformers_version"] and info["torch_version"]       # both installed in .venv
    assert isinstance(info["gpu"], str)


def test_the_code_commit_ignores_results_commits(tmp, monkeypatch):
    import subprocess

    def git(*args):
        return subprocess.run(["git", "-C", str(tmp), *args], check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q", "-b", "main")
    git("config", "user.name", "T")
    git("config", "user.email", "t@example.com")
    (tmp / "src").mkdir()
    (tmp / "src" / "code.py").write_text("A = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "code")
    code_commit = git("rev-parse", "HEAD")
    (tmp / "data").mkdir()
    (tmp / "data" / "INDEX.md").write_text("runs\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "results")                                # a later sync may rebase this one
    monkeypatch.setattr(provenance, "ROOT", tmp)
    assert provenance.git_info()["git_commit"] == code_commit


def test_segment_keys_are_what_git_info_and_environment_info_give(monkeypatch):
    monkeypatch.setenv(provenance.COMMIT_ENV, "abc123")
    have = {**provenance.git_info(), **provenance.environment_info()}
    assert set(provenance.SEGMENT_KEYS) <= set(have)


def test_the_code_paths_are_the_same_for_python_and_the_cluster_scripts():
    import re
    env = (provenance.ROOT / "scripts" / "cluster" / "env.sh").read_text(encoding="utf-8")
    listed = re.search(r'ELM_CODE_PATHS="([^"]+)"', env).group(1).split()
    assert tuple(listed) == provenance.CODE_PATHS


def test_a_docs_commit_is_not_a_code_commit(tmp, monkeypatch):
    import subprocess

    def git(*args):
        return subprocess.run(["git", "-C", str(tmp), *args], check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q", "-b", "main")
    git("config", "user.name", "T")
    git("config", "user.email", "t@example.com")
    (tmp / "src").mkdir()
    (tmp / "src" / "code.py").write_text("A = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "code")
    code_commit = git("rev-parse", "HEAD")
    (tmp / "HANDOFF.md").write_text("notes\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "docs")
    (tmp / "HANDOFF.md").write_text("more notes\n", encoding="utf-8")      # uncommitted docs: not a code change
    monkeypatch.setattr(provenance, "ROOT", tmp)
    info = provenance.git_info()
    assert info["git_commit"] == code_commit and info["code_warning"] is None
