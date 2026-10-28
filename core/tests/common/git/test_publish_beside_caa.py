"""An experiment's push (shared_core.common.git.publish) in a clone that also holds CAA's results (data/INDEX.md) and
other experiments' folders: a sync that finds only another folder's results changed commits its own runs and leaves
the push to the root's sync, and commit_results (sync.sh's first step) commits without fetch, rebase or push. Same
throwaway repositories as test_publish.py."""

import pytest

from shared_core.common.git import publish  # noqa: E402

from ..conftest import CAA_INDEX, EXP, RUNS, sh, write_run


def no_jobs(repo):
    return []


def test_sync_commits_but_does_not_push_while_another_folder_s_results_differ(repos):
    """CAA's data/INDEX.md (or another experiment's results) modified in the clone: git cannot rebase over it, and it
    is not this experiment's to commit, so the sync commits its own runs and leaves the push to the root's sync."""
    remote, _, cluster = repos
    before = sh(remote, "rev-parse", "main")
    (cluster / CAA_INDEX).write_text("# runs\n- filter/a CAA job's run\n", encoding="utf-8")
    write_run(cluster, "gap/2026-10-16_m_cand")
    out = publish.sync(cluster, jobs=no_jobs)
    assert out["committed"] and not out["pushed"] and CAA_INDEX in out["push_message"]
    assert "push_results.py --sync" in out["push_message"] and sh(remote, "rev-parse", "main") == before
    assert sh(cluster, "status", "--porcelain", "--untracked-files=no") == f"M {CAA_INDEX}"     # left as it was
    assert f"{RUNS}/gap/2026-10-16_m_cand/run.json" in sh(cluster, "show", "--name-only", "--format=", "HEAD")


def test_commit_results_commits_the_experiment_s_runs_and_manifest_without_fetch_or_push(repos, monkeypatch):
    remote, _, cluster = repos
    before = sh(remote, "rev-parse", "main")
    write_run(cluster, "gap/2026-10-16_m_cand")
    write_run(cluster, "steer/2026-10-17_m_screen", status="running")
    (cluster / EXP / "data" / "offsite.csv").write_text("path,kind,bytes,sha256,hf_path,uploaded\n", encoding="utf-8")
    (cluster / CAA_INDEX).write_text("# runs\n- filter/a\n", encoding="utf-8")   # CAA's: left for the root's sync
    calls, real = [], publish.git
    monkeypatch.setattr(publish, "git", lambda repo, *a, **k: calls.append(a[:1]) or real(repo, *a, **k))
    out = publish.commit_results(cluster)
    assert out["committed"] and not out["pushed"] and out["runs"] == ["gap/2026-10-16_m_cand"]
    assert out["skipped"] == [("steer/2026-10-17_m_screen", "not complete")]
    assert not {("fetch",), ("rebase",), ("push",)} & set(calls)
    assert set(sh(cluster, "show", "--name-only", "--format=", "HEAD").splitlines()) == {
        f"{RUNS}/gap/2026-10-16_m_cand/run.json", f"{RUNS}/gap/2026-10-16_m_cand/results.jsonl", f"{EXP}/data/offsite.csv"}
    assert sh(remote, "rev-parse", "main") == before
    (cluster / "src" / "code.py").write_text("VERSION = 99\n", encoding="utf-8")   # code differs: refused, nothing changed
    head = sh(cluster, "rev-parse", "HEAD")
    with pytest.raises(publish.PublishError, match="src/code.py"):
        publish.commit_results(cluster)
    assert sh(cluster, "rev-parse", "HEAD") == head
