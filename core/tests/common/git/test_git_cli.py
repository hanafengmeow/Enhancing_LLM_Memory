"""The git command line for publishing (shared_core.common.git.git_cli): the lock, commits of given paths, the
fast-forward check and the unfinished-operation check, on a throwaway repository."""

import os
import socket
import subprocess
import time

import pytest

from shared_core.common import claims  # noqa: E402
from shared_core.common.git import git_cli  # noqa: E402

from ..conftest import sh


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


def test_the_lock_names_its_holder_and_a_dead_holder_on_this_host_is_taken_over_at_once(repo):
    lock = repo / ".git" / git_cli.LOCK_NAME
    host = socket.gethostname()
    with git_cli.repo_lock(repo):
        assert git_cli.lock_owner(lock) == (os.getpid(), host)            # pid and host inside the lock
    assert not lock.exists()
    dead = subprocess.Popen(["true"]); dead.wait(); dead = dead.pid                                   # a process that has ended: its lock is stale
    lock.mkdir()
    (lock / git_cli.LOCK_OWNER).write_text(f"{dead} {host}\n", encoding="utf-8")
    slept = []
    with git_cli.repo_lock(repo, sleep=slept.append):                      # fresh (seconds old), but its holder is gone
        assert git_cli.lock_owner(lock) == (os.getpid(), host)
    assert slept == [] and not lock.exists()
    lock.mkdir()                                                          # a live holder on this host: waited for
    (lock / git_cli.LOCK_OWNER).write_text(f"{os.getpid()} {host}\n", encoding="utf-8")
    with pytest.raises(git_cli.GitError, match=f"pid {os.getpid()} on {host}.*rm -r"):
        with git_cli.repo_lock(repo, wait_s=10, step_s=5, sleep=slept.append):
            pass
    assert slept == [5, 5] and lock.is_dir()
    (lock / git_cli.LOCK_OWNER).write_text(f"{dead} another-node\n", encoding="utf-8")   # another host: cannot be checked
    with pytest.raises(git_cli.GitError, match="on another-node"):
        with git_cli.repo_lock(repo, wait_s=5, step_s=5, sleep=slept.append, alive=lambda pid: False):
            pass
    assert slept == [5, 5, 5] and lock.is_dir()                           # waited; taken over only by age (stale_s)
    old = time.time() - 2 * git_cli.LOCK_STALE_S
    os.utime(lock, (old, old))
    with git_cli.repo_lock(repo, sleep=slept.append):
        pass
    assert slept == [5, 5, 5] and not lock.exists()


def test_a_holder_on_this_host_whose_life_cannot_be_told_is_waited_for(repo):
    """The lock asks claims.pid_alive (the one owner of the check): None (the pid cannot be checked) is not a takeover."""
    assert git_cli.repo_lock.__wrapped__.__defaults__[-1] is claims.pid_alive
    lock = repo / ".git" / git_cli.LOCK_NAME
    lock.mkdir()
    (lock / git_cli.LOCK_OWNER).write_text(f"123 {socket.gethostname()}\n", encoding="utf-8")
    slept = []
    with pytest.raises(git_cli.GitError, match="pid 123"):
        with git_cli.repo_lock(repo, wait_s=5, step_s=5, sleep=slept.append, alive=lambda pid: None):
            pass
    assert slept == [5] and lock.is_dir()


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


def test_a_clone_in_the_middle_of_something_is_refused_with_the_way_out(repo):
    git_cli.check_clone_state(repo)                                       # a clean clone: fine
    (repo / ".git" / "rebase-merge").mkdir()                              # a sync killed during its rebase
    with pytest.raises(git_cli.GitError, match="a rebase is unfinished.*rebase --abort"):
        git_cli.check_clone_state(repo)
    (repo / ".git" / "rebase-merge").rmdir()
    lock = repo / ".git" / git_cli.INDEX_LOCK
    lock.write_text("", encoding="utf-8")                                 # a git command killed in the middle
    slept = []
    with pytest.raises(git_cli.GitError, match="index.lock exists.*rm "):
        git_cli.check_clone_state(repo, wait_s=3, step_s=1, sleep=slept.append)
    assert slept == [1, 1, 1]                                             # a running command would have released it
    git_cli.check_clone_state(repo, wait_s=3, step_s=1, sleep=lambda s: lock.unlink())   # released while waiting: fine


def test_tracked_files_are_those_in_git_s_index(repo, tmp_dir):
    (repo / "runs").mkdir()
    for name in ("a.json", "b.json"):
        (repo / "runs" / name).write_text("{}\n", encoding="utf-8")
    sh(repo, "add", "runs/a.json")                                        # staged counts: publish stages a run first
    assert git_cli.tracked_files(repo, "runs") == {"runs/a.json"}
    assert git_cli.tracked_files(repo / "runs", ".") == {"a.json"}       # relative to the folder asked from
    assert git_cli.tracked_files(tmp_dir / "no_such_folder", ".") is None


def test_pushes_are_cut_into_parts_below_the_limit(repo, tmp_dir, monkeypatch):
    remote = tmp_dir / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    sh(repo, "remote", "add", "origin", str(remote))
    assert git_cli.push(repo) == (True, "")
    for i in range(4):                                                    # four commits of about 3.3 kB of objects
        (repo / f"f{i}.bin").write_bytes(os.urandom(3000))
        sh(repo, "add", f"f{i}.bin")
        sh(repo, "commit", "-q", "-m", f"c{i}")
    commits = sh(repo, "rev-list", "--reverse", "origin/main..HEAD").split()
    assert 3000 < git_cli.objects_bytes(repo, commits[0], "origin/main") < 3600
    assert git_cli.push_parts(repo, max_bytes=7500) == [commits[1], commits[3]]   # two commits per push
    assert git_cli.push_parts(repo, max_bytes=10**9) == [commits[3]]               # everything in one push
    pushed, real = [], git_cli.push
    monkeypatch.setattr(git_cli, "push", lambda r, rev="HEAD": pushed.append(rev) or real(r, rev))
    ok, message = git_cli.push_in_parts(repo, max_bytes=7500)
    assert ok and pushed == [commits[1], commits[3]] and "2 parts" in message
    assert sh(remote, "rev-parse", "main") == commits[3] and git_cli.is_pushed(repo)


def test_is_pushed_follows_the_remote_tracking_branch(repo, tmp_dir):
    remote = tmp_dir / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    sh(repo, "remote", "add", "origin", str(remote))
    assert not git_cli.is_pushed(repo)                                    # nothing pushed yet
    assert git_cli.push(repo) == (True, "") and git_cli.is_pushed(repo)
    (repo / "a.txt").write_text("c\n", encoding="utf-8")
    sh(repo, "commit", "-q", "-am", "local")
    assert not git_cli.is_pushed(repo)
