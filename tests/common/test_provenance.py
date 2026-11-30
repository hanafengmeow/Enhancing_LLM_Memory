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
    assert 0.01 < provenance.peak_memory_gb() < 64                      # this process: tens of MB at least, in GB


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
    listed = re.search(r'ELM_CAA_CODE_PATHS="([^"]+)"', env).group(1).split()   # CAA's list (env.sh: also core/, experiments)
    assert tuple(listed) == provenance.CODE_PATHS


MINE = "config/experiments/filter_v3_measure.yaml"


@pytest.mark.parametrize("file, experiment, changes", [
    ("src/elm/common/runs.py", None, True),
    ("src/elm/vendor/dreaming_up_authors.py", None, True),
    ("scripts/filter/run_local.py", None, True),
    ("config/base.yaml", None, True),
    ("config/models.yaml", None, True),
    ("config/prompts/open_question.json", None, True),
    (MINE, MINE, True),                                       # the run's own experiment file
    ("config/experiments/steer_full.yaml", MINE, False),      # another experiment
    (MINE, None, False),                                      # a run started from flags names no experiment file
    ("src/elm/stages/filter/README.md", None, False),
    ("scripts/cluster/job.sh", None, False),                  # the cluster scripts submit, check and publish
    ("scripts/cluster/bench_model.py", None, False),
    ("pyproject.toml", None, False),
    ("requirements.txt", None, False),
    ("tests/common/test_runs.py", None, False),
    ("HANDOFF.md", None, False),
])
def test_what_can_change_the_rows_of_a_run(file, experiment, changes):
    assert provenance.changes_outputs(file, experiment) is changes


def test_output_changes_between_two_commits(tmp, monkeypatch):
    import subprocess

    def git(*args):
        return subprocess.run(["git", "-C", str(tmp), *args], check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q", "-b", "main")
    git("config", "user.name", "T")
    git("config", "user.email", "t@example.com")
    for name in ("src/elm/a.py", "src/elm/old.py", "src/elm/README.md", "config/base.yaml", MINE):
        (tmp / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp / name).write_text("1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "first")
    first = git("rev-parse", "HEAD")
    (tmp / "src/elm/README.md").write_text("2\n", encoding="utf-8")
    (tmp / "config/base.yaml").write_text("2\n", encoding="utf-8")
    git("mv", "src/elm/old.py", "src/elm/new.py")                     # a rename counts under both names
    git("add", "-A")
    git("commit", "-q", "-m", "second")
    second = git("rev-parse", "HEAD")
    monkeypatch.setattr(provenance, "ROOT", tmp)
    assert provenance.output_changes(first, second, MINE) == ["config/base.yaml", "src/elm/new.py", "src/elm/old.py"]
    assert provenance.output_changes(second, second, MINE) == []
    with pytest.raises(RuntimeError):
        provenance.output_changes("f" * 40, second)                     # a commit this clone does not have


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


def test_an_accepted_code_change_is_recorded_and_stated(monkeypatch):
    """One entry per acceptance (from, to, files, reason, date); the README states them; an empty reason is refused."""
    from elm.common.config import ConfigError
    a = provenance.acceptance("a" * 40, "b" * 40, ["src/elm/stages/vectors/checks.py", "scripts/vectors/build.py"],
                              "  the GPU tensors are complete; the tail recomputes the vectors and checks from them ")
    assert a["from"] == "a" * 40 and a["to"] == "b" * 40 and a["files"] == ["src/elm/stages/vectors/checks.py", "scripts/vectors/build.py"]
    assert a["reason"] == "the GPU tensors are complete; the tail recomputes the vectors and checks from them"
    assert len(a["date"]) == 19 and a["date"][10] == "T"
    with pytest.raises(ConfigError, match="needs a reason"):
        provenance.acceptance("a" * 40, "b" * 40, ["x.py"], "   ")
    card = {provenance.ACCEPTED_FIELD: [a]}
    assert provenance.is_accepted(card, "a" * 40, "b" * 40)
    assert not provenance.is_accepted(card, "a" * 40, "c" * 40) and not provenance.is_accepted({}, "a" * 40, "b" * 40)
    assert provenance.code_changes_lines({}) == [] and provenance.code_changes_lines({provenance.ACCEPTED_FIELD: []}) == []
    lines = provenance.code_changes_lines(card)
    assert lines[0] == "## Code changes accepted" and lines[-1] == ""
    assert lines[-2] == (f"- {a['date']}: commit `aaaaaaaaa` -> `bbbbbbbbb`, files `src/elm/stages/vectors/checks.py`, "
                         "`scripts/vectors/build.py`; reason: the GPU tensors are complete; the tail recomputes the vectors and checks from them")


def test_segments_with_adds_a_segment_only_when_the_provenance_changes():
    prov = {"git_commit": "a" * 40, "submitted_commit": None, "torch_version": "2.0", "transformers_version": "4.0", "gpu": "cpu"}
    segs = provenance.segments_with({}, prov, "t1")
    assert segs == [{**prov, "time": "t1"}]
    assert provenance.segments_with({"segments": segs}, prov, "t2") == segs                        # unchanged: no new entry
    later = provenance.segments_with({"segments": segs}, {**prov, "gpu": "NVIDIA H200"}, "t3")
    assert [s["gpu"] for s in later] == ["cpu", "NVIDIA H200"] and later[1]["time"] == "t3"
    old = {**prov, "updated": "t0"}                                                                # a card from before segments
    assert provenance.segments_with(old, prov, "t4") == [{**prov, "time": "t0"}]


def test_a_slow_git_at_job_start_is_waited_for_and_a_timeout_is_still_recorded(tmp, monkeypatch):
    """Gemini audit PR-1 (2026-11-30; the core's copy: 14023d9): a git call that takes 15 s (4 shards starting at once
    on the shared filesystem) is waited for, so the run records its commit; a call that runs past GIT_TIMEOUT_S is
    still recorded as a code_warning with no commit (and a cluster job then refuses: runs.check_code_commit), never
    guessed."""
    import subprocess
    real = subprocess.run
    git = lambda *a: real(["git", "-C", str(tmp), *a], check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
    git("init", "-q", "-b", "main")
    git("config", "user.name", "T")
    git("config", "user.email", "t@example.com")
    (tmp / "src").mkdir()
    (tmp / "src" / "code.py").write_text("A = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "code")
    monkeypatch.setattr(provenance, "ROOT", tmp)
    monkeypatch.delenv(provenance.COMMIT_ENV, raising=False)

    def slow(seconds):
        def run(cmd, *args, timeout=None, **kw):
            if timeout is not None and timeout < seconds:
                raise subprocess.TimeoutExpired(cmd, timeout)
            return real(cmd, *args, timeout=timeout, **kw)
        return run
    monkeypatch.setattr(provenance.subprocess, "run", slow(15))
    info = provenance.git_info()
    assert info["git_commit"] == git("rev-parse", "HEAD") and info["code_warning"] is None
    monkeypatch.setattr(provenance.subprocess, "run", slow(provenance.GIT_TIMEOUT_S + 1))
    info = provenance.git_info()
    assert info["git_commit"] is None and info["code_warning"].startswith("could not read git state")
