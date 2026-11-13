"""submit.sh's sync before a submission, on a stand-in cluster (conftest.py): plain git only (a login node never runs
our Python: user, 2026-10-15): fetch, refuse on uncommitted code or complete run folders (a file a run keeps out of
git, listed in its not_in_git.txt, is not one), push the clone's own commits, fast-forward to GitHub; refuse when both
sides have new commits (sync.sh rebases in a CPU job); a push that fails for another reason still lets the job go (the
clone has GitHub's code), while a failed fetch stops the submission."""

import json
import subprocess

from tests.scripts.cluster.conftest import EXP, EXP_STAGE
from tests.scripts.cluster.test_submit import job_calls

STAGE = "scripts/fake/run.py"


def finished_run(cluster, ref="gap/2026-10-16_m_cand", status="complete"):
    d = cluster.clone / "data" / "runs" / ref
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"run_id": d.name, "status": status}), encoding="utf-8")
    (d / "results.jsonl").write_text("{}\n", encoding="utf-8")
    return d


def committed_run(cluster, ref="gap/2026-10-16_m_cand"):
    """A run a job committed in the clone and could not push (what job.sh leaves behind)."""
    finished_run(cluster, ref)
    cluster.git("add", "-A", "--", "data/runs")
    cluster.git("commit", "-q", "-m", f"Results: {ref}")
    return cluster.git("rev-parse", "HEAD")


def submit(cluster, *args):
    return cluster.run("scripts/cluster/submit.sh", "--hours", "1", *args, STAGE, "complete", "0")


def test_the_sync_fast_forwards_to_github_s_new_code_with_git_alone(cluster):
    cluster.python_records_calls()                                       # any python call shows up in calls()
    new = cluster.push_from_laptop("src/elm/new.py", "X = 1\n", pull=False)
    assert cluster.git("rev-parse", "HEAD") != new
    p = submit(cluster)
    assert p.returncode == 0, p.stdout + p.stderr
    assert cluster.git("rev-parse", "HEAD") == new and "pulled 1 commit(s)" in p.stdout
    (call,) = job_calls(cluster)                                         # sbatch only: no python ran
    assert call.startswith("sbatch --partition=gpu") and f"ELM_HEAD={new}" in call


def test_the_sync_refuses_complete_runs_nobody_committed_and_ignores_runs_being_written(cluster):
    cluster.python_records_calls()
    finished_run(cluster, "steer/2026-10-16_m_screen", status="started")   # a job is writing it: fine
    p = submit(cluster)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "still being written by jobs, not committed (fine): steer/2026-10-16_m_screen" in p.stdout
    assert len(job_calls(cluster)) == 1
    finished_run(cluster)                                                # complete, and its job's publish failed
    p = submit(cluster)
    assert p.returncode == 1 and "nothing was submitted" in p.stderr
    assert "complete runs in" in p.stderr and "data/runs/gap/2026-10-16_m_cand" in p.stderr and "sync.sh" in p.stderr
    assert len(job_calls(cluster)) == 1 and cluster.git("status", "--porcelain", "--untracked-files=no") == ""


def test_the_sync_pushes_the_clone_s_own_commits(cluster):
    cluster.python_records_calls()
    head = committed_run(cluster)
    p = submit(cluster)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "pushed 1 commit(s)" in p.stdout and cluster.git("rev-parse", "origin/main") == head
    assert "data/runs/gap/2026-10-16_m_cand/run.json" in cluster.remote_files()
    assert len(job_calls(cluster)) == 1 and job_calls(cluster)[0].startswith("sbatch ")


def test_the_sync_refuses_when_both_sides_have_new_commits(cluster):
    cluster.python_records_calls()
    head = committed_run(cluster)
    new = cluster.push_from_laptop("src/elm/new.py", "X = 1\n", pull=False)
    p = submit(cluster)
    assert p.returncode == 1 and "nothing was submitted" in p.stderr
    assert "1 commit(s) that are not on GitHub" in p.stderr and "GitHub has 1 new commit(s)" in p.stderr
    assert "rebase" in p.stderr and "sync.sh" in p.stderr
    assert cluster.git("rev-parse", "HEAD") == head and cluster.git("rev-parse", "origin/main") == new   # untouched
    assert cluster.calls() == []


def test_a_sync_whose_push_failed_still_submits(cluster):
    hook = cluster.remote / "hooks" / "pre-receive"                     # GitHub refuses the push (too big, say)
    hook.write_text("#!/bin/sh\necho 'refused by the test hook' >&2\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    committed_run(cluster)                                               # results waiting to be pushed
    p = submit(cluster)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "refused by the test hook" in p.stderr and "NOT pushed" in p.stderr and "GitHub's code: submitting" in p.stderr
    assert len(job_calls(cluster)) == 1 and job_calls(cluster)[0].startswith("sbatch --partition=gpu")
    assert "gap/2026-10-16_m_cand" in cluster.git("log", "-1", "--format=%s")      # committed, waits for the next sync


def test_a_sync_that_could_not_fetch_submits_nothing(cluster):
    cluster.git("remote", "set-url", "origin", str(cluster.root / "no_such_remote.git"))
    p = submit(cluster)
    assert p.returncode == 1 and "nothing was submitted" in p.stderr and cluster.calls() == []


def test_the_sync_puts_back_an_index_a_running_job_rewrote(cluster):
    (cluster.clone / "data").mkdir(exist_ok=True)
    (cluster.clone / "data" / "INDEX.md").write_text("# runs\n- the laptop's\n", encoding="utf-8")
    cluster.git("add", "data/INDEX.md")
    cluster.git("commit", "-q", "-m", "index")
    cluster.git("push", "-q", "origin", "main")
    new = cluster.push_from_laptop("data/INDEX.md", "# runs\n- the laptop's\n- another\n", pull=False)
    (cluster.clone / "data" / "INDEX.md").write_text("# runs\n- a job's\n", encoding="utf-8")   # a job's run card rewrote it
    p = submit(cluster)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "data/INDEX.md was rewritten by a running job" in p.stdout and cluster.git("rev-parse", "HEAD") == new


def test_the_sync_skips_a_file_the_run_keeps_out_of_git(cluster):
    """The file over 95 MB of a committed run stays untracked, listed in its not_in_git.txt (publish.py): not a
    complete run nobody committed (gap/2026-10-18's candidate_logp.jsonl, 168 MB, 2026-10-18); an unlisted file is."""
    committed_run(cluster)
    d = cluster.clone / "data" / "runs" / "gap" / "2026-10-16_m_cand"
    (d / "not_in_git.txt").write_text("# not in git\nbig.jsonl\t167501919\n", encoding="utf-8")
    cluster.git("add", "--", "data/runs")
    cluster.git("commit", "-q", "-m", "Results: the list of files not in git")
    (d / "big.jsonl").write_text("{}\n", encoding="utf-8")
    p = submit(cluster)
    assert p.returncode == 0, p.stdout + p.stderr
    (d / "other.jsonl").write_text("{}\n", encoding="utf-8")
    p = submit(cluster)
    assert p.returncode == 1 and "complete runs in" in p.stderr and "data/runs/gap/2026-10-16_m_cand" in p.stderr


def test_a_complete_experiment_run_nobody_committed_is_refused_and_one_being_written_is_not(cluster):
    """The same refusal for an experiment's runs (<name>/data/runs/; experiments.txt): a complete one needs sync.sh, which
    commits each experiment's runs first; a run a job is still writing goes through."""
    d = cluster.clone / EXP / "data" / "runs" / "sample" / "2026-10-16_m_x"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"run_id": d.name, "status": "started"}), encoding="utf-8")
    p = submit(cluster)
    assert p.returncode == 0 and f"{EXP}/data/runs/sample/2026-10-16_m_x" in p.stdout, p.stdout + p.stderr
    (d / "run.json").write_text(json.dumps({"run_id": d.name, "status": "complete"}), encoding="utf-8")
    before = len(job_calls(cluster))
    p = submit(cluster)
    assert p.returncode == 1 and f"complete runs in {cluster.clone} are not committed: {EXP}/data/runs/sample/2026-10-16_m_x" in p.stderr
    assert "sync.sh" in p.stderr and len(job_calls(cluster)) == before


def test_an_experiment_folder_the_pull_removed_is_refused_before_anything_is_submitted(cluster):
    """submit.sh starts again from the pulled commit, so it reads the pulled registry: a laptop that removed the folder
    and its experiments.txt line makes the submission stop there (exit 2, no sbatch), not queue a GPU job that would
    stop in job.sh."""
    laptop = cluster.root / "laptop"
    cluster.push_from_laptop("docs/notes.md", "1\n", pull=False)              # makes the laptop clone
    registry = (laptop / "experiments.txt").read_text(encoding="utf-8")
    (laptop / "experiments.txt").write_text("".join(ln for ln in registry.splitlines(True) if not ln.startswith(EXP)),
                                            encoding="utf-8")
    subprocess.run(["git", "-C", str(laptop), "rm", "-rq", EXP], check=True)
    subprocess.run(["git", "-C", str(laptop), "commit", "-qam", f"{EXP} removed"], check=True)
    subprocess.run(["git", "-C", str(laptop), "push", "-q", "origin", "main"], check=True)
    p = cluster.run("scripts/cluster/submit.sh", "--hours", "1", "--no-backup", EXP_STAGE, "complete", "0")
    # submit.sh starts again from the pulled commit, whose first check finds the script gone with its folder
    assert p.returncode == 2 and "starting again from" in p.stdout, p.stdout + p.stderr
    assert f"no such script in the project: {EXP_STAGE}" in p.stderr, p.stdout + p.stderr
    assert job_calls(cluster) == []


def test_after_a_pull_the_job_spec_is_read_from_the_pulled_commit(cluster):
    """2026-11-13: a spec changed on GitHub was read before the pull, so the job got the new code with the old spec's
    arguments (hq task 29: no --tag, refused on the old run folder). After a pull submit.sh starts again from the
    pulled commit, so the spec's arguments and the code are of one commit."""
    path = "config/experiments/e5.job"
    cluster.push_from_laptop(path, f"JOB_SCRIPT={STAGE}\nJOB_ARGS=(complete old-args)\n")           # the clone has it
    new = cluster.push_from_laptop(path, f"JOB_SCRIPT={STAGE}\nJOB_ARGS=(complete new-args)\n", pull=False)
    p = cluster.run("scripts/cluster/submit.sh", "--hours", "1", "--job", path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "pulled 1 commit(s)" in p.stdout and "starting again from" in p.stdout
    (call,) = job_calls(cluster)
    assert "new-args" in call and "old-args" not in call and f"ELM_HEAD={new}" in call


def test_a_job_spec_that_is_only_on_github_is_pulled_before_it_is_read(cluster):
    """code-review of ac8f21b: a spec pushed from the laptop and not yet in the clone was refused ("no such job spec")
    before the pull. The sync now comes first, so the spec is found in the pulled commit."""
    path = "config/experiments/only_on_github.job"
    new = cluster.push_from_laptop(path, f"JOB_SCRIPT={STAGE}\nJOB_ARGS=(complete from-github)\n", pull=False)
    p = cluster.run("scripts/cluster/submit.sh", "--hours", "1", "--job", path)
    assert p.returncode == 0, p.stdout + p.stderr
    (call,) = job_calls(cluster)
    assert "from-github" in call and f"ELM_HEAD={new}" in call


def test_a_pulled_change_of_the_platform_s_settings_is_used(cluster):
    """code-review of ac8f21b: the platform file exports its defaults (export X=${X:-default}); the first process's
    values reached the re-exec, so a pulled change of the account was ignored. The sync runs in a subshell now."""
    platform = (cluster.clone / "scripts/cluster/platforms/explorer.sh").read_text(encoding="utf-8")
    assert "export ELM_ACCOUNT=${ELM_ACCOUNT:-cs7980.202710}" in platform
    cluster.push_from_laptop("scripts/cluster/platforms/explorer.sh",
                             platform.replace("${ELM_ACCOUNT:-cs7980.202710}", "${ELM_ACCOUNT:-new.account}"), pull=False)
    p = submit(cluster)
    assert p.returncode == 0, p.stdout + p.stderr
    (call,) = job_calls(cluster)
    assert "--account=new.account" in call and "cs7980.202710" not in call


def test_the_restart_keeps_every_option_and_syncs_once(cluster):
    """After a pull submit.sh starts again with --no-sync and the options as given: an argument with a space stays one
    argument, and the sync's messages appear once (a second sync would print them again)."""
    finished_run(cluster, "steer/2026-10-16_m_screen", status="started")       # the sync names it each time it runs
    cluster.push_from_laptop("docs/notes.md", "1\n", pull=False)
    p = cluster.run("scripts/cluster/submit.sh", "--hours", "1", "--name", "two words", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    assert p.stdout.count("still being written by jobs") == 1 and p.stdout.count("starting again from") == 1
    (call,) = job_calls(cluster)
    assert "--job-name=two words" in call
