"""A sync (shared_core.common.git.publish.sync) while jobs run from their snapshots (scripts/cluster/job.sh, 2026-10-15): such
jobs write runs (and a CAA job data/INDEX.md) into the clone and publish under its lock at any moment, so a sync waits
for that lock instead of taking it over, and a CAA job's rewrite of data/INDEX.md during the sync's rebase never drops
a results commit. Same throwaway repositories as test_publish.py."""

import pytest

from shared_core.common.git import git_cli, publish  # noqa: E402

from ..conftest import CAA_INDEX, RUNS, remote_files, sh, write_run


def no_jobs(repo):
    return []


def test_a_sync_never_drops_a_results_commit_when_a_caa_job_rewrites_its_index_during_the_rebase(repos):
    remote, laptop, cluster = repos
    write_run(laptop, "label/2026-10-16_m_labels")                       # the laptop's run: the clone must rebase
    sh(laptop, "add", "-A")
    sh(laptop, "commit", "-q", "-m", "labels")
    sh(laptop, "push", "-q", "origin", "main")
    for ref in ("gap/2026-10-16_m_a", "gap/2026-10-16_m_b"):              # two jobs' commits, not pushed
        write_run(cluster, ref)
        assert not publish.publish_job(cluster, [ref])["pushed"]
    head = sh(cluster, "rev-parse", "HEAD")
    hook = cluster / ".git" / "hooks" / "post-commit"                     # a running CAA job writes a run card (and
    hook.write_text('#!/bin/sh\nd=$(git rev-parse --git-dir)\n'           # so data/INDEX.md) during the rebase
                    f'[ -d "$d/rebase-merge" ] && [ ! -e "$d/wrote" ] && touch "$d/wrote" && echo "- job" >> {CAA_INDEX}\n'
                    'exit 0\n', encoding="utf-8")
    hook.chmod(0o755)
    try:
        out = publish.sync(cluster, jobs=no_jobs)
    except publish.PublishError as e:                                   # git 2.39: the pick is refused
        assert "would be overwritten" in str(e) and (cluster / ".git" / "wrote").exists()
        assert sh(cluster, "rev-parse", "HEAD") == head and not git_cli.operation_in_progress(cluster)
        return                                                           # nothing changed: the next sync goes on
    assert out["pushed"]
    assert {f"{RUNS}/gap/2026-10-16_m_a/run.json", f"{RUNS}/gap/2026-10-16_m_b/run.json"} <= remote_files(remote)
    assert (cluster / ".git" / "wrote").exists()                         # the job did write during the rebase


def test_a_sync_waits_for_the_lock_of_a_job_that_is_publishing(repos):
    _, _, cluster = repos
    (cluster / ".git" / git_cli.LOCK_NAME).mkdir()                       # a job running from its snapshot publishes
    waits = []

    def lock(repo, **kw):                                                # the real lock, with a sleep that records
        return git_cli.repo_lock(repo, wait_s=10.0, sleep=lambda s: waits.append(s), **kw)
    with pytest.raises(publish.PublishError, match="held"):
        publish.sync(cluster, jobs=no_jobs, lock=lock)
    assert sum(waits) >= 10.0                                            # it waited, and did not take the lock over
    assert (cluster / ".git" / git_cli.LOCK_NAME).is_dir()
