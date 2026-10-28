"""A run is continued only by code that writes the same rows (shared_core.common.runs.check_code_commit): the commits it was
written by, the files that can change rows (provenance.output_changes), and the user's explicit acceptance of a change
that cannot touch the stored rows (--accept-code-change REASON, recorded in run.json)."""

import json

import pytest

from shared_core.common import provenance, runs  # noqa: E402

from .conftest import git_repo, sh

EXP = "core_test_experiment"          # the experiment the core's conftest names and registers
STAGE_PY, README = f"{EXP}/src/{EXP}/stage.py", f"{EXP}/src/{EXP}/README.md"
MINE = f"{EXP}/config/experiments/mine.yaml"


def test_a_run_is_continued_only_by_the_code_commit_that_started_it(tmp, monkeypatch):
    monkeypatch.delenv(provenance.COMMIT_ENV, raising=False)            # not a cluster job
    runs.write_run_card(tmp, settings={"a": 1}, status="started")
    runs.check_settings(tmp, {"a": 1})                                  # the same process: the same commit
    runs.write_run_card(tmp, status="complete")                         # ... written and finished in one process
    started = runs.read_run_card(tmp)["git_commit"]
    if started is None:
        pytest.skip("not a git checkout: no commit to compare")
    other = "f" * 40 if started != "f" * 40 else "e" * 40
    monkeypatch.setattr(runs, "git_info", lambda: {"git_commit": other, "code_warning": None})
    runs.write_run_card(tmp, status="started")                          # writing a card is not continuing
    (tmp / runs.RUN_CARD).write_text(json.dumps({**runs.read_run_card(tmp), "git_commit": started}), encoding="utf-8")
    with pytest.raises(runs.RunConfigError, match=f"written by the code of commit {started[:9]}.*now at commit "
                                                 f"{other[:9]}, and git cannot compare the two"):
        runs.check_settings(tmp, {"a": 1})                              # a commit this clone does not have
    monkeypatch.setattr(runs, "git_info", lambda: {"git_commit": None, "code_warning": "not a git repository"})
    runs.check_settings(tmp, {"a": 1})                                  # unknown now: allowed


def commit_all(folder, message):
    sh(folder, "add", "-A")
    sh(folder, "commit", "-q", "-m", message)
    return sh(folder, "rev-parse", "HEAD")


def project_with_a_run(tmp, monkeypatch):
    """A throwaway project with each kind of file, a run written at its first commit (``start``), and a later commit
    that changes nothing that writes rows: ``(project, run, start, later)``."""
    project = git_repo(tmp / "project")
    for name in (STAGE_PY, README, "scripts/cluster/job.sh", MINE, "config/experiments/other.yaml"):
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_text("first\n", encoding="utf-8")
    start = commit_all(project, "start")
    monkeypatch.setattr(provenance, "REPO", project)
    monkeypatch.delenv(provenance.COMMIT_ENV, raising=False)
    run = tmp / "run"
    run.mkdir()
    runs.write_run_card(run, settings={"a": 1}, status="started",
                        experiment={"file": MINE, "sha256": "x"})
    for name in (README, "config/experiments/other.yaml", "scripts/cluster/job.sh"):
        (project / name).write_text("changed\n", encoding="utf-8")
    later = commit_all(project, "a README, a CAA experiment, a cluster script")
    return project, run, start, later


def test_a_run_continues_across_commits_that_cannot_change_its_rows(tmp, monkeypatch):
    project, run, start, later = project_with_a_run(tmp, monkeypatch)
    runs.check_settings(run, {"a": 1})                                  # nothing that writes rows changed: continued
    card = runs.write_run_card(run, status="partial")
    assert [s["git_commit"] for s in card["segments"]] == [start, later]   # the new code version is a new segment
    (project / STAGE_PY).write_text("changed\n", encoding="utf-8")
    (project / MINE).write_text("changed\n", encoding="utf-8")
    newest = commit_all(project, "code and this run's own experiment")
    with pytest.raises(runs.RunConfigError, match=f"written by the code of commit {start[:9]}.*now at commit "
                                                 f"{newest[:9]}.*differ: {MINE}, {STAGE_PY}"
                                                 ".*--accept-code-change REASON"):
        runs.check_settings(run, {"a": 1})


def test_the_user_can_accept_a_code_change_that_cannot_touch_the_stored_rows(tmp, monkeypatch, capsys):
    """2026-10-15: the vectors runs a and c_mid (GPU tensors complete, the CPU tail OOM-killed) are finished at a later
    commit with --accept-code-change REASON: recorded in run.json, one entry per recorded commit that differs (the run's
    segments), the accepted pairs then pass without the flag, a further code change is refused again and a second
    acceptance appends, and no other check (settings, claims, upstream) is bypassed."""
    project, run, start, later = project_with_a_run(tmp, monkeypatch)
    runs.check_settings(run, {"a": 1})
    runs.write_run_card(run, status="partial")                          # a second segment, at ``later``
    (project / STAGE_PY).write_text("changed\n", encoding="utf-8")
    newest = commit_all(project, "code")
    with pytest.raises(runs.RunConfigError, match="--accept-code-change REASON"):
        runs.check_settings(run, {"a": 1})
    with pytest.raises(runs.ConfigError, match="needs a reason"):
        runs.check_settings(run, {"a": 1}, accept_code_change=" ")
    assert provenance.ACCEPTED_FIELD not in runs.read_run_card(run)
    reason = "the GPU tensors are complete; the tail recomputes the vectors and checks from them"
    runs.check_settings(run, {"a": 1}, accept_code_change=reason)
    card = runs.read_run_card(run)
    entries = card[provenance.ACCEPTED_FIELD]
    assert [(e["from"], e["to"], e["files"], e["reason"]) for e in entries] == [
        (start, newest, [STAGE_PY], reason), (later, newest, [STAGE_PY], reason)]
    assert entries[0]["date"][:10] == card["updated"][:10] and card["git_commit"] == newest
    assert [s["git_commit"] for s in card["segments"]] == [start, later, newest]
    assert f"code change {start[:9]} -> {newest[:9]} accepted ({STAGE_PY}); reason: {reason}" in capsys.readouterr().out
    runs.check_settings(run, {"a": 1})                                  # the accepted pairs: no flag needed any more
    assert len(runs.read_run_card(run)[provenance.ACCEPTED_FIELD]) == 2   # ... and nothing appended
    with pytest.raises(runs.RunConfigError, match="different settings"):  # the other checks stay
        runs.check_settings(run, {"a": 2}, accept_code_change=reason)
    (project / STAGE_PY).write_text("changed again\n", encoding="utf-8")
    third = commit_all(project, "code again")
    with pytest.raises(runs.RunConfigError, match=f"commit {start[:9]}.*now at commit {third[:9]}.*differ: {STAGE_PY}"):
        runs.check_settings(run, {"a": 1})                              # a new change: refused again without the flag
    runs.check_settings(run, {"a": 1}, accept_code_change="still only the tail")
    entries = runs.read_run_card(run)[provenance.ACCEPTED_FIELD]        # a second acceptance appends
    assert [(e["from"], e["to"], e["reason"]) for e in entries[2:]] == [(c, third, "still only the tail") for c in (start, later, newest)]
    assert len(entries) == 5
    assert "## Code changes accepted" in "\n".join(provenance.code_changes_lines(runs.read_run_card(run)))


def test_inside_a_job_an_unknown_code_version_is_refused(tmp, monkeypatch):
    monkeypatch.setattr(runs, "git_info", lambda: {"git_commit": None, "code_warning": "could not read git state: timed out"})
    monkeypatch.setenv(provenance.COMMIT_ENV, "a" * 40)                 # a cluster job (submit.sh sets it)
    with pytest.raises(runs.RunConfigError, match="cannot be read .*timed out.*inside a cluster job"):
        runs.check_settings(tmp, {"a": 1})                              # a new run too: it would record no version
    monkeypatch.delenv(provenance.COMMIT_ENV)
    runs.check_settings(tmp, {"a": 1})                                  # the laptop without git: allowed
