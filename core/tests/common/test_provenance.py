"""What made a run: the code version and the environment (shared_core.common.provenance)."""

import tempfile
from pathlib import Path

import pytest

from shared_core.common import config, provenance  # noqa: E402

EXP = "core_test_experiment"          # the experiment the core's conftest names and registers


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
    (tmp / EXP / "data").mkdir(parents=True)
    (tmp / EXP / "data" / "offsite.csv").write_text("one\n", encoding="utf-8")
    (tmp / "core" / "src").mkdir(parents=True)
    (tmp / "core" / "src" / "code.py").write_text("A = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "x")
    monkeypatch.setattr(provenance, "REPO", tmp)
    monkeypatch.delenv(provenance.COMMIT_ENV, raising=False)
    (tmp / EXP / "data" / "offsite.csv").write_text("two\n", encoding="utf-8")   # results change during every run
    info = provenance.git_info()
    assert info["code_warning"] is None and len(info["git_commit"]) == 40 and "submitted_commit" not in info
    (tmp / "core" / "src" / "code.py").write_text("A = 2\n", encoding="utf-8")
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
    (tmp / EXP / "src").mkdir(parents=True)
    (tmp / EXP / "src" / "code.py").write_text("A = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "code")
    code_commit = git("rev-parse", "HEAD")
    for results in (tmp / EXP / "data" / "runs" / "x", tmp / "core" / "data" / "inputs", tmp / "data" / "runs" / "y"):
        results.mkdir(parents=True)                                     # the experiment's, the core's and CAA's data/
        (results / "run.json").write_text("{}\n", encoding="utf-8")
    (tmp / "src").mkdir()
    (tmp / "src" / "elm.py").write_text("CAA = 1\n", encoding="utf-8")   # CAA's code is not this experiment's code
    git("add", "-A")
    git("commit", "-q", "-m", "results")                                # a later sync may rebase this one
    monkeypatch.setattr(provenance, "REPO", tmp)
    assert provenance.git_info()["git_commit"] == code_commit


def test_segment_keys_are_what_git_info_and_environment_info_give(monkeypatch):
    monkeypatch.setenv(provenance.COMMIT_ENV, "abc123")
    have = {**provenance.git_info(), **provenance.environment_info()}
    assert set(provenance.SEGMENT_KEYS) <= set(have)


def test_the_code_paths_are_the_core_the_registry_and_the_experiment_without_their_data():
    """The cluster's env.sh gives an experiment's job the same list (elm_job_code_paths; checked in
    tests/scripts/cluster/test_env.py)."""
    assert provenance.code_paths() == ("core", ":(exclude)core/data", "experiments.txt", EXP, f":(exclude){EXP}/data")


def test_without_a_named_experiment_the_code_version_is_an_error_not_a_warning(monkeypatch):
    """Review of 2026-10-28, C2: git_info's except used to turn it into git_commit None, which check_code_commit allows
    outside a job."""
    monkeypatch.delenv(config.EXPERIMENT_ENV)
    with pytest.raises(config.ConfigError, match="use_experiment"):
        provenance.git_info()


MINE = f"{EXP}/config/experiments/select_small.yaml"


@pytest.mark.parametrize("file, experiment, changes", [
    ("core/src/shared_core/common/runs.py", None, True),
    ("core/src/shared_core/vendor/matcher.py", None, True),
    (f"{EXP}/src/{EXP}/select/pipeline.py", None, True),
    (f"{EXP}/scripts/select/run.py", None, True),
    ("core/config/base.yaml", None, True),
    ("core/config/models.yaml", None, True),
    ("core/config/prompts/open_question.json", None, True),
    (MINE, MINE, True),                                       # the run's own experiment file
    (f"{EXP}/config/experiments/select_large.yaml", MINE, True),   # any file of the experiment's config/ (not elm's rule)
    ("src/elm/common/runs.py", None, False),                  # CAA's code, config and scripts
    ("config/base.yaml", None, False),
    ("config/prompts/open_question.json", None, False),
    ("scripts/filter/run_local.py", None, False),
    ("bipo/src/bipo/train/pipeline.py", None, False),         # another experiment
    ("core/scripts/push_results.py", None, False),            # push and backup move rows, never change them
    ("core/README.md", None, False),
    (f"{EXP}/src/{EXP}/select/README.md", None, False),
    (f"{EXP}/docs/designdoc.md", None, False),
    (f"{EXP}/tests/select/test_pipeline.py", None, False),
    ("core/tests/common/test_runs.py", None, False),
    ("scripts/cluster/job.sh", None, False),                  # the cluster scripts submit, check and publish
    ("pyproject.toml", None, False),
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
    for name in ("core/src/shared_core/a.py", "core/src/shared_core/old.py", "core/src/shared_core/README.md",
                 "core/config/base.yaml", MINE):
        (tmp / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp / name).write_text("1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "first")
    first = git("rev-parse", "HEAD")
    (tmp / "core/src/shared_core/README.md").write_text("2\n", encoding="utf-8")
    (tmp / "core/config/base.yaml").write_text("2\n", encoding="utf-8")
    git("mv", "core/src/shared_core/old.py", "core/src/shared_core/new.py")   # a rename counts under both names
    git("add", "-A")
    git("commit", "-q", "-m", "second")
    second = git("rev-parse", "HEAD")
    monkeypatch.setattr(provenance, "REPO", tmp)
    assert provenance.output_changes(first, second, MINE) == ["core/config/base.yaml", "core/src/shared_core/new.py",
                                                              "core/src/shared_core/old.py"]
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
    (tmp / "core" / "src").mkdir(parents=True)
    (tmp / "core" / "src" / "code.py").write_text("A = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "code")
    code_commit = git("rev-parse", "HEAD")
    (tmp / "HANDOFF.md").write_text("notes\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "docs")
    (tmp / "HANDOFF.md").write_text("more notes\n", encoding="utf-8")      # uncommitted docs: not a code change
    monkeypatch.setattr(provenance, "REPO", tmp)
    info = provenance.git_info()
    assert info["git_commit"] == code_commit and info["code_warning"] is None


def test_an_accepted_code_change_is_recorded_and_stated(monkeypatch):
    """One entry per acceptance (from, to, files, reason, date); the README states them; an empty reason is refused."""
    from shared_core.common.config import ConfigError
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
    """Gemini audit PR-1 (2026-11-30): a git call that takes 15 s (4 shards starting at once on the shared filesystem)
    is waited for, so the run records its commit; a call that runs past GIT_TIMEOUT_S is still recorded as a
    code_warning with no commit (and a cluster job then refuses: runs.check_code_commit), never guessed."""
    import subprocess
    real = subprocess.run
    git = lambda *a: real(["git", "-C", str(tmp), *a], check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
    git("init", "-q", "-b", "main")
    git("config", "user.name", "T")
    git("config", "user.email", "t@example.com")
    (tmp / "core" / "src").mkdir(parents=True)
    (tmp / "core" / "src" / "code.py").write_text("A = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "code")
    monkeypatch.setattr(provenance, "REPO", tmp)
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


def test_the_gpu_field_names_every_card_the_process_sees(monkeypatch):
    """Code review, 2026-12-16: a 70B run on 2 H200 cards recorded only card 0's name. One card reads as before."""
    assert provenance.cards([]) == "cpu"
    assert provenance.cards(["NVIDIA H200"]) == "NVIDIA H200"
    assert provenance.cards(["NVIDIA H200", "NVIDIA H200"]) == "2 x NVIDIA H200"
    assert provenance.cards(["NVIDIA H200", "NVIDIA A100 80GB PCIe"]) == "NVIDIA H200, NVIDIA A100 80GB PCIe"

    class Cuda:
        is_available = staticmethod(lambda: True)
        device_count = staticmethod(lambda: 2)
        get_device_name = staticmethod(lambda i: "NVIDIA H200")

    class Torch:
        cuda = Cuda
    monkeypatch.setitem(provenance.sys.modules, "torch", Torch)
    assert provenance.environment_info()["gpu"] == "2 x NVIDIA H200"

