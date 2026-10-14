"""The git command line for publishing (elm.common.git_cli): the lock, commits of given paths, the
fast-forward check and the unfinished-operation check, on a throwaway repository."""

import os
import subprocess
import time

import pytest

from elm.common import git_cli


def sh(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture()
def repo(tmp_dir):
    r = tmp_dir / "repo"
    subprocess.run(["git", "init", "-q", "-b", "main", str(r)], check=True)
    sh(r, "config", "user.name", "Test User")
    sh(r, "config", "user.email", "test@example.com")
    (r / "a.txt").write_text("a\n", encoding="utf-8")
    sh(r, "add", "-A")
    sh(r, "commit", "-q", "-m", "start")
    return r


def test_the_lock_waits_for_another_holder_and_takes_over_a_stale_one(repo):
    lock = repo / ".git" / git_cli.LOCK_NAME
    lock.mkdir()
    slept = []
    with pytest.raises(git_cli.GitError, match="held"):
        with git_cli.repo_lock(repo, wait_s=10, step_s=5, sleep=slept.append):
            pass
    assert slept == [5, 5] and lock.exists()
    old = time.time() - 2 * git_cli.LOCK_STALE_S
    os.utime(lock, (old, old))                                           # its job died long ago
    with git_cli.repo_lock(repo, sleep=slept.append):
        assert lock.exists()
    assert not lock.exists()
    lock.mkdir()
    with git_cli.repo_lock(repo, wait_s=0, stale_s=0):                    # sync: any lock is a dead one's
        pass
    assert not lock.exists()


def test_a_commit_holds_exactly_the_given_paths(repo):
    for name in ("mine.txt", "other.txt"):
        (repo / name).write_text(name, encoding="utf-8")
    sh(repo, "add", "mine.txt", "other.txt")
    assert git_cli.commit(repo, "mine", ["mine.txt"])
    assert sh(repo, "show", "--name-only", "--format=", "HEAD") == "mine.txt"
    assert sh(repo, "diff", "--cached", "--name-only") == "other.txt"      # still staged, not committed
    assert not git_cli.commit(repo, "again", ["mine.txt"]) and not git_cli.commit(repo, "none", [])


def test_tracked_changes_and_unfinished_operations(repo):
    assert git_cli.tracked_changes(repo) == [] and not git_cli.operation_in_progress(repo)
    (repo / "a.txt").write_text("b\n", encoding="utf-8")
    (repo / "new.txt").write_text("n\n", encoding="utf-8")                # untracked: not a tracked change
    assert git_cli.tracked_changes(repo) == ["a.txt"]
    (repo / ".git" / "MERGE_HEAD").write_text("x\n", encoding="utf-8")
    assert git_cli.operation_in_progress(repo)


def test_is_pushed_follows_the_remote_tracking_branch(repo, tmp_dir):
    remote = tmp_dir / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    sh(repo, "remote", "add", "origin", str(remote))
    assert not git_cli.is_pushed(repo)                                    # nothing pushed yet
    assert git_cli.push(repo) == (True, "") and git_cli.is_pushed(repo)
    (repo / "a.txt").write_text("c\n", encoding="utf-8")
    sh(repo, "commit", "-q", "-am", "local")
    assert not git_cli.is_pushed(repo)
