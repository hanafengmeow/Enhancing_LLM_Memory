"""job.sh, the body of every cluster job, on a stand-in cluster (conftest.py): each job runs the code of the commit it
was submitted from, from its own snapshot (a git worktree in ~/elm_jobs/<job id>, without data/), and writes its
results into the clone's data/; a pull into the clone meanwhile changes nothing under it. python must import elm
from the snapshot (the login shell's PYTHONPATH points at an old copy), and the command's exit status decides what
happens to the waiting tasks of a chain (scancel is a stand-in that records its calls) and to the snapshot; the job
always publishes and ends with a read-only check that GitHub is reachable."""

import os

ARRAY = {"SLURM_JOB_ID": "1001", "SLURM_ARRAY_JOB_ID": "1000", "SLURM_ARRAY_TASK_ID": "1",
         "SLURM_ARRAY_TASK_MAX": "2", "SLURM_JOB_NAME": "t"}
TASK2 = {**ARRAY, "SLURM_JOB_ID": "1002", "SLURM_ARRAY_TASK_ID": "2"}
CANCEL = "scancel --state=PENDING 1000"
STAGE = "scripts/fake/run.py"
RUNS = "data/runs/filter"


def test_a_finished_run_cancels_the_waiting_tasks_is_published_and_its_snapshot_removed(cluster):
    p = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm=ARRAY)
    assert p.returncode == 0, p.stdout + p.stderr
    elm = os.path.join(os.path.realpath(cluster.jobs), "1000", "src", "elm", "__init__.py")
    assert f"elm: {elm} | model cache: {cluster.store / 'hf_cache' / 'hub'}" in p.stdout   # env.sh dropped both
    assert cluster.calls() == [CANCEL] and "every run it wrote is complete" in p.stdout
    assert "on GitHub" in p.stdout and "GitHub: reachable" in p.stdout
    assert f"{RUNS}/2026-10-16_m_t-complete/run.json" in cluster.remote_files()
    assert "code snapshot removed" in p.stdout and not cluster.snapshot("1000").exists()
    assert "1000" not in cluster.git("worktree", "list")                 # git forgot it too


def test_the_results_go_to_the_clone_and_the_snapshot_has_no_data(cluster):
    p = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "0", slurm=ARRAY)
    assert p.returncode == 0, p.stdout + p.stderr
    snap = cluster.snapshot("1000")
    assert (cluster.clone / RUNS / "2026-10-16_m_t-partial" / "run.json").is_file()      # ELM_DATA_ROOT = the clone
    assert (snap / "src" / "elm").is_dir() and not (snap / "data").exists()
    assert "filter/2026-10-16_m_t-partial" in (cluster.logs / "runs_1000.txt").read_text(encoding="utf-8")


def test_config_and_prompts_come_from_the_snapshot_and_the_data_from_the_clone(cluster):
    """A job reads base.yaml, models.yaml and the prompts from its snapshot (common/config.ROOT: the project the
    package was imported from) and reads and writes data/ in the clone (ELM_DATA_ROOT, config.data_root); the
    .env of the clone is not needed (none exists in the stand-in). The clone's config changing after submission
    (a pull) does not reach the job."""
    old = cluster.submitted()                                            # submitted with base.yaml's qwen3-32b
    cluster.push_from_laptop("config/base.yaml", "model: {default: other-model}\n")   # pulled while the job waits
    p = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "0", slurm={**ARRAY, **old})   # partial: the snapshot stays
    assert p.returncode == 0, p.stdout + p.stderr
    snap = os.path.realpath(cluster.snapshot("1000"))
    line = next(ln for ln in p.stdout.splitlines() if ln.startswith("stage: "))
    assert line.startswith(f"stage: config qwen3-32b from {snap}/config | prompt {snap}/config/prompts/open_question.json")
    assert line.endswith(f"| data {os.path.realpath(cluster.clone)}") and "old_clone" not in line
    assert (cluster.jobs / "1000" / "config" / "prompts" / "open_question.json").is_file()
    assert not (cluster.clone / ".env").exists() and not (cluster.jobs / "1000" / ".env").exists()


def test_a_pull_after_submission_does_not_stop_the_job_and_it_runs_its_own_code(cluster):
    old = cluster.submitted()                                            # submit.sh recorded this commit
    cluster.push_from_laptop(STAGE, "import sys\nsys.exit(5)\n")         # new code arrives while the job waits
    assert cluster.git("rev-parse", "HEAD") != old["ELM_HEAD"]
    p = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm={**ARRAY, **old})
    assert p.returncode == 0, p.stdout + p.stderr                        # the old code ran: exit 0, a complete run
    assert (cluster.clone / RUNS / "2026-10-16_m_t-complete" / "run.json").is_file()
    assert "STOP" not in p.stderr


def test_two_chains_from_different_commits_each_run_their_own_code(cluster):
    first = cluster.submitted()
    p1 = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "0", slurm={**ARRAY, **first})
    assert p1.returncode == 0, p1.stdout + p1.stderr
    stage = (cluster.clone / STAGE).read_text(encoding="utf-8").replace('f"t-{status}"', 'f"t2-{status}"')
    cluster.push_from_laptop(STAGE, stage)                               # pulled after chain 1 was submitted
    second = cluster.submitted()                                         # chain 2 is submitted from the new code
    other = {**ARRAY, "SLURM_JOB_ID": "2001", "SLURM_ARRAY_JOB_ID": "2000"}
    p2 = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "0", slurm={**other, **second})
    assert p2.returncode == 0, p2.stdout + p2.stderr
    p3 = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm={**TASK2, **first})   # chain 1, task 2
    assert p3.returncode == 0, p3.stdout + p3.stderr
    runs = sorted(d.name for d in (cluster.clone / RUNS).iterdir())
    assert runs == ["2026-10-16_m_t-complete", "2026-10-16_m_t-partial", "2026-10-16_m_t2-partial"]
    assert cluster.git("-C", str(cluster.snapshot("2000")), "rev-parse", "HEAD") == second["ELM_HEAD"]
    assert not cluster.snapshot("1000").exists()                         # chain 1 ended well: its snapshot is gone


def test_task_2_of_a_chain_reuses_the_snapshot_of_task_1(cluster):
    p1 = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "kill", slurm=ARRAY)   # the time limit
    assert p1.returncode == 143 and "made now" in p1.stdout
    assert "kept for the next task" in p1.stdout and cluster.snapshot("1000").is_dir()
    # (another run than task 1's: the stand-in cannot ask Slurm whether killed task 1 still holds its claim)
    p2 = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm=TASK2)
    assert p2.returncode == 0, p2.stdout + p2.stderr
    assert "reused (made by an earlier task of this chain)" in p2.stdout
    assert "code snapshot removed" in p2.stdout and not cluster.snapshot("1000").exists()   # the chain ended well


def test_a_snapshot_of_another_commit_is_refused(cluster):
    cluster.run("scripts/cluster/job.sh", STAGE, "partial", "kill", slurm=ARRAY)
    new = cluster.push_from_laptop(STAGE, "import sys\nsys.exit(5)\n")
    p = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "0", slurm={**TASK2, "ELM_HEAD": new})
    assert p.returncode == 1 and "STOP" in p.stderr and "not" in p.stderr and new[:7] in p.stderr


def test_a_run_left_partial_keeps_the_waiting_tasks(cluster):
    cluster.git("remote", "set-url", "origin", str(cluster.root / "no_such_remote.git"))   # GitHub unreachable
    p = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "0", slurm=ARRAY)
    assert p.returncode == 0, p.stdout + p.stderr
    assert cluster.calls() == [] and "not complete" in p.stdout and "filter/2026-10-16_m_t-partial" in p.stdout
    assert "GitHub: NOT reachable" in p.stdout


def test_a_python_error_cancels_the_waiting_tasks_and_keeps_the_snapshot(cluster):
    p = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "1", slurm=ARRAY)
    assert p.returncode == 1                                             # the job fails (Slurm: FAILED, the FAIL mail)
    assert cluster.calls() == [CANCEL] and "python failed with exit status 1" in p.stderr
    assert "runs committed: none" in p.stdout and "GitHub: reachable" in p.stdout   # it still publishes and checks
    assert "kept for a look at the failure" in p.stdout and cluster.snapshot("1000").is_dir()
    single = {k: v for k, v in ARRAY.items() if not k.startswith("SLURM_ARRAY")}
    assert cluster.run("scripts/cluster/job.sh", STAGE, "partial", "1", slurm=single).returncode == 1
    assert cluster.calls() == [CANCEL]                                   # a single job has nothing to cancel
    assert cluster.snapshot("1001").is_dir()                             # a single job's snapshot: its job id


def test_a_task_killed_at_its_time_limit_cancels_nothing(cluster):
    p = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "kill", slurm=ARRAY)
    assert p.returncode == 143 and cluster.calls() == [] and "python was killed (exit 143" in p.stdout


def test_a_job_stops_when_python_imports_elm_from_another_copy(cluster):
    cluster.python_imports_elm_from(cluster.root / "old_clone" / "src", first=True)   # shadows the snapshot
    p = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm=ARRAY)
    assert p.returncode == 1 and "job.sh: STOP:" in p.stderr and "not from the snapshot" in p.stderr
    assert not (cluster.clone / "data" / "runs").exists() and cluster.calls() == []   # the command never ran


def test_a_job_not_submitted_by_submit_sh_stops(cluster):
    env = {k: v for k, v in cluster.env.items() if k != "ELM_HEAD"}
    cluster.env = env
    p = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm=ARRAY)
    assert p.returncode == 1 and "ELM_HEAD is not set" in p.stderr and not cluster.jobs.exists()
