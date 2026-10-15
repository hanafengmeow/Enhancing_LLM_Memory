"""job.sh, the body of every cluster job, on a stand-in cluster (conftest.py): python must import elm from the clone
(the login shell's PYTHONPATH points at an old copy), and the command's exit status decides what happens to the
waiting tasks of a chain (scancel is a stand-in that records its calls); the job always publishes and ends with a
read-only check that GitHub is reachable."""

import os

ARRAY = {"SLURM_JOB_ID": "1001", "SLURM_ARRAY_JOB_ID": "1000", "SLURM_ARRAY_TASK_ID": "1", "SLURM_JOB_NAME": "t"}
CANCEL = "scancel --state=PENDING 1000"
STAGE = "scripts/fake/run.py"


def test_a_finished_run_cancels_the_waiting_tasks_and_is_published(cluster):
    p = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm=ARRAY)
    assert p.returncode == 0, p.stdout + p.stderr
    elm = os.path.realpath(cluster.clone / "src" / "elm" / "__init__.py")
    assert f"elm: {elm} | model cache: {cluster.store / 'hf_cache' / 'hub'}" in p.stdout   # env.sh dropped both
    assert cluster.calls() == [CANCEL] and "every run it wrote is complete" in p.stdout
    assert "on GitHub" in p.stdout and "GitHub: reachable" in p.stdout
    run_card = "data/runs/filter/2026-10-16_m_t-complete/run.json"
    assert run_card in cluster.remote_files()


def test_a_run_left_partial_keeps_the_waiting_tasks(cluster):
    cluster.git("remote", "set-url", "origin", str(cluster.root / "no_such_remote.git"))   # GitHub unreachable
    p = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "0", slurm=ARRAY)
    assert p.returncode == 0, p.stdout + p.stderr
    assert cluster.calls() == [] and "not complete" in p.stdout and "filter/2026-10-16_m_t-partial" in p.stdout
    assert "GitHub: NOT reachable" in p.stdout


def test_a_python_error_cancels_the_waiting_tasks(cluster):
    p = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "1", slurm=ARRAY)
    assert p.returncode == 1                                             # the job fails (Slurm: FAILED, the FAIL mail)
    assert cluster.calls() == [CANCEL] and "python failed with exit status 1" in p.stderr
    assert "runs committed: none" in p.stdout and "GitHub: reachable" in p.stdout   # it still publishes and checks
    single = {k: v for k, v in ARRAY.items() if not k.startswith("SLURM_ARRAY")}
    assert cluster.run("scripts/cluster/job.sh", STAGE, "partial", "1", slurm=single).returncode == 1
    assert cluster.calls() == [CANCEL]                                   # a single job has nothing to cancel


def test_a_task_killed_at_its_time_limit_cancels_nothing(cluster):
    p = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "kill", slurm=ARRAY)
    assert p.returncode == 143 and cluster.calls() == [] and "python was killed (exit 143" in p.stdout


def test_a_job_stops_when_python_imports_elm_from_another_copy(cluster):
    cluster.python_imports_elm_from(None)                               # the environment points at another clone
    p = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm=ARRAY)
    assert p.returncode == 1 and "job.sh: STOP:" in p.stderr and "elm" in p.stderr
    assert not (cluster.clone / "data" / "runs").exists() and cluster.calls() == []   # the command never ran
