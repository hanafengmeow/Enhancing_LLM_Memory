"""Run results reach GitHub through git (elm.common.publish), on throwaway repositories: a bare "GitHub"
remote, a "laptop" clone that pushes code and its own runs, and a "cluster" clone where jobs write runs."""

import json
import subprocess

import pytest

from elm.common import git_cli, publish, runs


def sh(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def identity(repo):
    sh(repo, "config", "user.name", "Test User")
    sh(repo, "config", "user.email", "test@example.com")


def write_run(repo, ref, status="complete", files=None):
    d = repo / "data" / "runs" / ref
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps({"run_id": d.name, "status": status}), encoding="utf-8")
    for name, text in (files or {"results.jsonl": f"{ref}\n"}).items():
        (d / name).write_text(text, encoding="utf-8")
    return d


def index_of(repo):
    """The stand-in for runs.rebuild_index: one line per run folder of THIS clone."""
    def rebuild():
        root = repo / "data" / "runs"
        rows = sorted(p.parent.relative_to(root).as_posix() for p in root.rglob("run.json")) if root.is_dir() else []
        (repo / "data" / "INDEX.md").write_text("# runs\n" + "".join(f"- {r}\n" for r in rows), encoding="utf-8")
    return rebuild


@pytest.fixture()
def repos(tmp_dir):
    remote, laptop, cluster = tmp_dir / "github.git", tmp_dir / "laptop", tmp_dir / "cluster"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(laptop)], check=True)
    identity(laptop)
    (laptop / "src").mkdir()
    (laptop / "src" / "code.py").write_text("VERSION = 1\n", encoding="utf-8")
    (laptop / ".gitignore").write_text("data/runs/**/diffs_*.pt\n", encoding="utf-8")
    write_run(laptop, "filter/2026-10-05_m_full")
    index_of(laptop)()
    sh(laptop, "add", "-A")
    sh(laptop, "commit", "-q", "-m", "start")
    sh(laptop, "remote", "add", "origin", str(remote))
    sh(laptop, "push", "-q", "origin", "main")
    subprocess.run(["git", "clone", "-q", str(remote), str(cluster)], check=True)
    identity(cluster)
    return remote, laptop, cluster


def remote_files(remote):
    return set(sh(remote, "ls-tree", "-r", "--name-only", "main").splitlines())


def no_jobs(repo):
    return []


def test_a_job_commits_only_its_complete_runs_and_pushes_a_fast_forward(repos):
    remote, _, cluster = repos
    write_run(cluster, "gap/2026-10-16_m_cand")                                  # this job's, complete
    write_run(cluster, "vectors/caa/2026-10-16_m_c1")                            # another job's, complete
    write_run(cluster, "filter/2026-10-16_m_smoke5", status="running")           # this job's, not finished
    (cluster / "data" / "runs" / "gap" / "2026-10-16_m_cand" / "diffs_c1.pt").write_text("x", encoding="utf-8")
    out = publish.publish_job(cluster, ["gap/2026-10-16_m_cand", "filter/2026-10-16_m_smoke5", "gap/2026-10-16_m_cand",
                                        "filter/no_such_run"], index_of(cluster), label="job 7")
    assert out["committed"] and out["pushed"] and out["runs"] == ["gap/2026-10-16_m_cand"]
    assert [ref for ref, _ in out["skipped"]] == ["filter/2026-10-16_m_smoke5", "filter/no_such_run"]
    files = remote_files(remote)
    assert "data/runs/gap/2026-10-16_m_cand/results.jsonl" in files and "data/INDEX.md" in files
    assert not any("caa" in f or "smoke5" in f or f.endswith(".pt") for f in files)   # nobody else's, nothing ignored
    assert sh(remote, "log", "-1", "--format=%an|%s", "main") == "Test User|Results: gap/2026-10-16_m_cand (job 7)"
    assert "on GitHub" in publish.describe(out)


def test_a_job_never_rebases_when_the_laptop_pushed_meanwhile(repos):
    remote, laptop, cluster = repos
    start = sh(cluster, "rev-parse", "HEAD")
    (laptop / "src" / "code.py").write_text("VERSION = 2\n", encoding="utf-8")
    sh(laptop, "commit", "-q", "-am", "new code")
    sh(laptop, "push", "-q", "origin", "main")
    write_run(cluster, "gap/2026-10-16_m_cand")
    out = publish.publish_job(cluster, ["gap/2026-10-16_m_cand"], index_of(cluster))
    assert out["committed"] and not out["pushed"]                                # left for sync
    assert (cluster / "src" / "code.py").read_text(encoding="utf-8") == "VERSION = 1\n"   # the code did not change
    assert sh(cluster, "rev-parse", "HEAD~1") == start
    assert "NOT pushed" in publish.describe(out)


def test_a_job_with_no_finished_run_commits_nothing_and_does_not_push(repos):
    _, _, cluster = repos
    write_run(cluster, "steer/2026-10-16_m_screen", status="running")
    head = sh(cluster, "rev-parse", "HEAD")
    sh(cluster, "remote", "set-url", "origin", "/no/such/remote")       # a push would fail: none is tried
    out = publish.publish_job(cluster, publish.job_refs(None), index_of(cluster))
    assert not out["committed"] and out["pushed"] and out["push_message"] == publish.NOTHING_NEW
    assert sh(cluster, "rev-parse", "HEAD") == head


def test_a_job_commits_only_its_own_paths(repos):
    remote, _, cluster = repos
    (cluster / "stray.txt").write_text("staged by someone else\n", encoding="utf-8")
    sh(cluster, "add", "stray.txt")
    write_run(cluster, "gap/2026-10-16_m_cand")
    assert publish.publish_job(cluster, ["gap/2026-10-16_m_cand"], index_of(cluster))["pushed"]
    assert "stray.txt" not in remote_files(remote) and "stray.txt" in sh(cluster, "diff", "--cached", "--name-only")


def test_sync_commits_what_is_left_rebases_and_rebuilds_the_index_on_a_conflict(repos):
    remote, laptop, cluster = repos
    write_run(laptop, "label/2026-10-16_m_labels")                              # the laptop's own run ...
    index_of(laptop)()                                                          # ... changes INDEX.md too
    (laptop / "src" / "code.py").write_text("VERSION = 2\n", encoding="utf-8")
    sh(laptop, "add", "-A")
    sh(laptop, "commit", "-q", "-m", "labels and new code")
    sh(laptop, "push", "-q", "origin", "main")
    write_run(cluster, "gap/2026-10-16_m_cand")
    assert not publish.publish_job(cluster, ["gap/2026-10-16_m_cand"], index_of(cluster))["pushed"]   # committed here
    write_run(cluster, "vectors/caa/2026-10-17_m_c1")                            # finished, never published by its job
    write_run(cluster, "steer/2026-10-17_m_screen", status="running")            # still running elsewhere: stays out
    out = publish.sync(cluster, index_of(cluster), jobs=no_jobs)
    assert out["pushed"] and out["runs"] == ["vectors/caa/2026-10-17_m_c1"]
    assert out["skipped"] == [("steer/2026-10-17_m_screen", "not complete")]
    files = remote_files(remote)
    assert {"data/runs/gap/2026-10-16_m_cand/results.jsonl", "data/runs/label/2026-10-16_m_labels/results.jsonl",
            "data/runs/vectors/caa/2026-10-17_m_c1/results.jsonl"} <= files
    assert not any("screen" in f for f in files)
    index = sh(remote, "show", "main:data/INDEX.md")
    assert all(r in index for r in ("gap/2026-10-16_m_cand", "label/2026-10-16_m_labels", "vectors/caa/2026-10-17_m_c1"))
    assert "<<<<" not in index
    assert (cluster / "src" / "code.py").read_text(encoding="utf-8") == "VERSION = 2\n"   # the laptop's code arrived
    assert sh(cluster, "status", "--porcelain", "--untracked-files=no") == ""
    assert sh(cluster, "rev-parse", "HEAD") == sh(remote, "rev-parse", "main")


def test_sync_refuses_while_a_job_uses_the_clone(repos):
    _, _, cluster = repos
    with pytest.raises(publish.PublishError, match="queued or running"):
        publish.sync(cluster, index_of(cluster), jobs=lambda repo: ["123 v3-measure RUNNING"])


def test_sync_refuses_other_changes_before_it_changes_anything(repos):
    remote, laptop, _ = repos
    before, head = sh(remote, "rev-parse", "main"), sh(laptop, "rev-parse", "HEAD")
    (laptop / "src" / "code.py").write_text("VERSION = 99\n", encoding="utf-8")   # work in progress on the laptop
    write_run(laptop, "label/2026-10-16_m_labels")
    with pytest.raises(publish.PublishError, match="src/code.py.*commit or stash"):
        publish.sync(laptop, index_of(laptop), jobs=no_jobs)
    assert sh(remote, "rev-parse", "main") == before and sh(laptop, "rev-parse", "HEAD") == head   # nothing committed
    assert (laptop / "src" / "code.py").read_text(encoding="utf-8") == "VERSION = 99\n"         # the edit is kept


def test_sync_refuses_an_unfinished_rebase_and_takes_over_a_dead_lock(repos):
    remote, _, cluster = repos
    (cluster / ".git" / "rebase-merge").mkdir()
    with pytest.raises(publish.PublishError, match="unfinished"):
        publish.sync(cluster, index_of(cluster), jobs=no_jobs)
    (cluster / ".git" / "rebase-merge").rmdir()
    (cluster / ".git" / git_cli.LOCK_NAME).mkdir()                       # left by a killed job a moment ago
    write_run(cluster, "gap/2026-10-16_m_cand")
    assert publish.sync(cluster, index_of(cluster), jobs=no_jobs)["pushed"]
    assert not (cluster / ".git" / git_cli.LOCK_NAME).exists()


def test_an_error_in_the_middle_of_a_rebase_restores_the_clone(repos):
    _, laptop, cluster = repos
    write_run(laptop, "label/2026-10-16_m_labels")
    index_of(laptop)()
    sh(laptop, "add", "-A")
    sh(laptop, "commit", "-q", "-m", "labels")
    sh(laptop, "push", "-q", "origin", "main")
    write_run(cluster, "gap/2026-10-16_m_cand")
    publish.publish_job(cluster, ["gap/2026-10-16_m_cand"], index_of(cluster))      # committed, not pushed
    head = sh(cluster, "rev-parse", "HEAD")
    calls = []

    def broken_index():                                                  # works once (the sync's commit), then fails
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("a run.json could not be read")
        index_of(cluster)()
    with pytest.raises(RuntimeError, match="could not be read"):
        publish.sync(cluster, broken_index, jobs=no_jobs)
    assert not git_cli.operation_in_progress(cluster) and sh(cluster, "rev-parse", "HEAD") == head


def test_a_conflict_outside_the_index_aborts_the_rebase(repos):
    remote, laptop, cluster = repos
    write_run(laptop, "gap/2026-10-16_m_cand", files={"results.jsonl": "the laptop's\n"})
    sh(laptop, "add", "-A")
    sh(laptop, "commit", "-q", "-m", "laptop")
    sh(laptop, "push", "-q", "origin", "main")
    write_run(cluster, "gap/2026-10-16_m_cand", files={"results.jsonl": "the cluster's\n"})
    with pytest.raises(publish.PublishError, match="rebase onto origin/main stopped"):
        publish.sync(cluster, index_of(cluster), jobs=no_jobs)
    assert not (cluster / ".git" / "rebase-merge").exists() and sh(cluster, "status", "--porcelain") == ""


def test_files_over_the_limit_never_reach_git_and_are_listed(repos):
    remote, _, cluster = repos
    run = write_run(cluster, "steer/2026-10-16_m_screen", files={"small.csv": "a\n", "scores.jsonl": "x" * 200})
    out = publish.publish_job(cluster, ["steer/2026-10-16_m_screen"], index_of(cluster), max_bytes=100)
    assert out["pushed"] and out["too_big"] == [("data/runs/steer/2026-10-16_m_screen/scores.jsonl", 200)]
    files = remote_files(remote)
    assert {"data/runs/steer/2026-10-16_m_screen/small.csv", "data/runs/steer/2026-10-16_m_screen/not_in_git.txt"} <= files
    assert "data/runs/steer/2026-10-16_m_screen/scores.jsonl" not in files
    blob = sh(cluster, "hash-object", str(run / "scores.jsonl"))
    assert subprocess.run(["git", "-C", str(cluster), "cat-file", "-e", blob]).returncode != 0   # git kept no copy
    assert runs.files_not_in_git(run) == {"scores.jsonl": "200"}
    assert "NOT IN GIT" in publish.describe(out) and "Not in git" in sh(remote, "log", "-1", "--format=%b", "main")


def test_a_commit_needs_the_clone_s_identity(repos, tmp_dir, monkeypatch):
    _, _, cluster = repos
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_dir / "no_global_config"))   # like the cluster: no ~/.gitconfig
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    sh(cluster, "config", "--unset", "user.name")
    write_run(cluster, "gap/2026-10-16_m_cand")
    with pytest.raises(publish.PublishError, match="user.name"):
        publish.publish_job(cluster, ["gap/2026-10-16_m_cand"], index_of(cluster))


def test_our_jobs_are_the_ones_working_in_this_clone(repos, monkeypatch):
    _, _, cluster = repos
    monkeypatch.setattr(publish.shutil, "which", lambda name: None)
    assert publish.our_jobs(cluster) == []                                        # the laptop: no Slurm
    monkeypatch.setattr(publish.shutil, "which", lambda name: "/usr/bin/squeue")
    rows = f"11|v3-measure|RUNNING|{cluster}\n12|grading|PENDING|/home/someone/else\n"
    monkeypatch.setattr(publish.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=rows, stderr=""))
    assert publish.our_jobs(cluster) == ["11 v3-measure RUNNING"]


def test_nothing_is_published_into_a_clone_in_the_middle_of_something(repos, monkeypatch):
    _, _, cluster = repos
    write_run(cluster, "gap/2026-10-16_m_cand")
    head = sh(cluster, "rev-parse", "HEAD")
    (cluster / ".git" / "rebase-merge").mkdir()                          # a sync killed during its rebase
    with pytest.raises(publish.PublishError, match="a rebase is unfinished.*rebase --abort"):
        publish.publish_job(cluster, ["gap/2026-10-16_m_cand"], index_of(cluster))
    (cluster / ".git" / "rebase-merge").rmdir()
    (cluster / ".git" / git_cli.INDEX_LOCK).write_text("", encoding="utf-8")   # a git command killed in the middle
    monkeypatch.setattr(git_cli.time, "sleep", lambda s: None)          # the wait for a running command, skipped
    with pytest.raises(publish.PublishError, match="index.lock exists"):
        publish.publish_job(cluster, ["gap/2026-10-16_m_cand"], index_of(cluster))
    with pytest.raises(publish.PublishError, match="index.lock exists"):
        publish.sync(cluster, index_of(cluster), jobs=no_jobs)
    assert sh(cluster, "rev-parse", "HEAD") == head                      # nothing was committed
    (cluster / ".git" / git_cli.INDEX_LOCK).unlink()                     # docs/cluster.md f: removed by hand
    assert publish.publish_job(cluster, ["gap/2026-10-16_m_cand"], index_of(cluster))["pushed"]


def test_a_big_publish_goes_in_parts_with_the_run_card_last(repos):
    remote, _, cluster = repos
    write_run(cluster, "steer/2026-10-16_m_screen", files={f"scores_{i}.jsonl": "x" * 400 for i in range(5)})
    out = publish.publish_job(cluster, ["steer/2026-10-16_m_screen"], index_of(cluster), part_bytes=1000)
    assert out["committed"] and out["pushed"] and "3 parts" in out["push_message"]
    subjects = sh(remote, "log", "-3", "--format=%s", "main").splitlines()
    assert subjects == [f"Results: steer/2026-10-16_m_screen (part {i} of 3)" for i in (3, 2, 1)]
    run = "data/runs/steer/2026-10-16_m_screen"
    assert sh(remote, "show", "--name-only", "--format=", "main~2").splitlines() == [f"{run}/scores_0.jsonl", f"{run}/scores_1.jsonl"]
    assert sh(remote, "show", "--name-only", "--format=", "main").splitlines() == ["data/INDEX.md", f"{run}/run.json",
                                                                                  f"{run}/scores_4.jsonl"]
    # a run folder on GitHub has its run.json only once all its files are there: parts 1 and 2 are not yet a run


def test_sync_goes_on_when_only_the_push_fails(repos, monkeypatch):
    remote, laptop, cluster = repos
    (laptop / "src" / "code.py").write_text("VERSION = 2\n", encoding="utf-8")
    sh(laptop, "commit", "-q", "-am", "new code")
    sh(laptop, "push", "-q", "origin", "main")
    hook = remote / "hooks" / "pre-receive"                              # GitHub refuses every push from now on
    hook.write_text("#!/bin/sh\necho 'refused by the test hook' >&2\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    write_run(cluster, "gap/2026-10-16_m_cand")
    out = publish.sync(cluster, index_of(cluster), jobs=no_jobs)
    assert out["committed"] and not out["pushed"] and "refused by the test hook" in out["push_message"]
    assert (cluster / "src" / "code.py").read_text(encoding="utf-8") == "VERSION = 2\n"   # the code is GitHub's
    assert "NOT pushed" in publish.describe(out) and "code is GitHub's" in publish.describe(out)
    assert "gap/2026-10-16_m_cand" in sh(cluster, "log", "-1", "--format=%s")       # committed, waiting in the clone
    fetches, real = [], publish.git

    def second_fetch_fails(repo, *args, **kw):
        if args[:1] == ("fetch",):
            fetches.append(args)
            if len(fetches) > 1:
                raise publish.PublishError("git fetch: network is unreachable")
        return real(repo, *args, **kw)
    monkeypatch.setattr(publish, "git", second_fetch_fails)             # the first attempt fetched and rebased
    out = publish.sync(cluster, index_of(cluster), jobs=no_jobs)
    assert not out["pushed"] and "then the fetch failed: git fetch: network" in out["push_message"]
    monkeypatch.setattr(publish, "git", real)
    sh(cluster, "remote", "set-url", "origin", str(remote.parent / "no_such_remote"))
    with pytest.raises(publish.PublishError, match="fetch"):
        publish.sync(cluster, index_of(cluster), jobs=no_jobs)           # GitHub's code never arrived: an error


def test_unfinished_names_the_runs_of_a_job_that_are_not_complete(repos):
    _, _, cluster = repos
    write_run(cluster, "gap/2026-10-16_m_cand")
    write_run(cluster, "steer/2026-10-16_m_screen", status="partial")
    refs = ["gap/2026-10-16_m_cand", "steer/2026-10-16_m_screen", "filter/no_such_run"]
    assert publish.unfinished(cluster, refs) == [("steer/2026-10-16_m_screen", "not complete (status 'partial')"),
                                                 ("filter/no_such_run", "no such run folder under data/runs/")]
    assert publish.unfinished(cluster, []) == []                         # a job that wrote no run


def test_job_refs_reads_the_job_s_list(tmp_dir):
    f = tmp_dir / "runs_9.txt"
    assert publish.job_refs(f) == [] and publish.job_refs(None) == []
    f.write_text("filter/a\nvectors/caa/b\n", encoding="utf-8")
    assert publish.job_refs(f) == ["filter/a", "vectors/caa/b"]
