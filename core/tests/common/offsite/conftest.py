"""Shared by the offsite tests: a throwaway git repository (``clone``) whose <EXP>/ is the data root, run folders in
its <EXP>/data/runs/, and a Hugging Face store that keeps its files in a dict (``FakeStore``), so no test reaches the
network."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from shared_core.common.config import DATA_ROOT_ENV  # noqa: E402
from core.tests.common.conftest import EXP, RUNS, git_repo, sh  # noqa: E402


@pytest.fixture()
def clone(tmp_dir, monkeypatch):
    repo = git_repo(tmp_dir / "clone")
    (repo / ".gitignore").write_text(f"{RUNS}/vectors/**/diffs_*.pt\n", encoding="utf-8")
    sh(repo, "add", ".gitignore")
    sh(repo, "commit", "-q", "-m", "init")
    monkeypatch.setenv(DATA_ROOT_ENV, str(repo / EXP))          # job.sh: <the clone>/<experiment>
    return repo


def make_run(repo: Path, ref: str, status: str = "complete", files: dict | None = None, commit: bool = True) -> Path:
    """A run folder with run.json and ``files``; committed (only what git does not ignore) when ``commit``."""
    d = repo / RUNS / ref
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps({"status": status}), encoding="utf-8")
    for name, text in (files or {}).items():
        (d / name).write_text(text, encoding="utf-8")
    if commit:
        sh(repo, "add", f"{EXP}/data")
        sh(repo, "commit", "-q", "-m", ref)
    return d


class FakeStore:
    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.uploads: list[str] = []
        self.commits: list[str] = []

    def paths(self):
        return set(self.files)

    def upload(self, files, message):
        for local, hf_path in files:
            self.files[hf_path] = Path(local).read_bytes()
            self.uploads.append(hf_path)
        self.commits.append(message)

    def download(self, hf_path, into):
        out = Path(into) / hf_path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.files[hf_path])
        return out

    def sha256(self, hf_path, scratch):
        return hashlib.sha256(self.files[hf_path]).hexdigest()


@pytest.fixture()
def store():
    return FakeStore()


def remove(path: Path) -> None:
    shutil.rmtree(path) if path.is_dir() else path.unlink()
