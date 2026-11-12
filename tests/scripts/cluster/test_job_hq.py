"""job.sh as a task on HyperQueue's list (submit.sh --hq; conftest.py's stand-in cluster): the task runs inside a
worker's allocation, a Slurm job of hq's own that runs many tasks one after another, so its snapshot, its list of
runs and its publish are named by the key submit.sh made (ELM_JOB_KEY), never by that Slurm job; a task cut by its
worker's time limit starts again in another allocation and finds its snapshot; nothing of the allocation is a chain
of ours (no scancel); a command that ends by itself with a run left open ends the task as failed, since hq starts a
task again only after it lost its worker; and the backup runs at the end of the task (ELM_BACKUP), after the publish,
whatever the command's outcome (as an sbatch submission's backup job, afterany). The task's own copy of job.sh
(submit.sh --hq) goes with the snapshot. The sbatch jobs: test_job.py."""

import os

from .conftest import EXP, EXP_CODE_PATHS, EXP_STAGE

STAGE = "scripts/fake/run.py"
RUNS = "data/runs/filter"
KEY = "hq_20261112-040000_t"
# the worker's allocation, here even a job array with a task waiting: hq's, none of it is this task's chain
TASK = {"ELM_JOB_KEY": KEY, "SLURM_JOB_ID": "7001", "SLURM_ARRAY_JOB_ID": "7000", "SLURM_ARRAY_TASK_ID": "1",
        "SLURM_ARRAY_TASK_MAX": "2", "SLURM_JOB_NAME": "gpu-short-h200-1", "HQ_JOB_ID": "12", "HQ_INSTANCE_ID": "0"}
# a stand-in for the backup scripts: records its arguments where the stand-in scancel and sbatch record theirs
RECORDER = ('import os, sys\nwith open(os.environ["STUB_LOG"], "a", encoding="utf-8") as f:\n'
            '    f.write("backup " + " ".join(sys.argv[1:]) + "\\n")\n')


def test_an_hq_task_is_named_by_its_key_and_the_worker_s_slurm_job_is_not_its_chain(cluster):
    cluster.logs.mkdir(parents=True, exist_ok=True)
    copy = cluster.logs / f"job_{KEY}.sh"                                 # submit.sh --hq's copy of job.sh for this task
    copy.write_text("# the task's copy\n", encoding="utf-8")
    p = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm=TASK)
    assert p.returncode == 0, p.stdout + p.stderr
    assert not copy.exists()                                              # removed with the snapshot
    assert f"hq task {KEY} (hq job 12, start 0) in the worker's allocation 7001" in p.stdout
    assert f"code snapshot: {os.path.realpath(cluster.jobs)}/{KEY} at " in p.stdout.replace(str(cluster.jobs), os.path.realpath(cluster.jobs))
    assert cluster.calls() == []                                          # no scancel of the allocation's array
    assert f"{RUNS}/2026-10-16_m_t-complete/run.json" in cluster.remote_files()
    assert "filter/2026-10-16_m_t-complete" in (cluster.logs / f"runs_{KEY}.txt").read_text(encoding="utf-8")
    assert not (cluster.logs / "runs_7000.txt").exists() and not (cluster.logs / "runs_7001.txt").exists()
    assert f"(hq task {KEY})" in cluster.git("log", "-1", "--format=%s")   # the publish's commit names the task
    assert "code snapshot removed" in p.stdout and not cluster.snapshot(KEY).exists()
    assert not cluster.snapshot("7000").exists() and not cluster.snapshot("7001").exists()


def test_an_hq_task_cut_by_its_worker_starts_again_in_another_allocation_from_its_snapshot(cluster):
    cluster.logs.mkdir(parents=True, exist_ok=True)
    copy = cluster.logs / f"job_{KEY}.sh"
    copy.write_text("# the task's copy\n", encoding="utf-8")
    first = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "kill", slurm=TASK)   # python killed: the time limit
    assert first.returncode == 143 and "made now" in first.stdout and cluster.snapshot(KEY).is_dir()
    assert copy.exists()                                                  # kept for the next start
    # (another run than the first start's, by its date: the stand-in's stage cannot resume a run)
    again = {**TASK, "SLURM_JOB_ID": "7105", "SLURM_ARRAY_JOB_ID": "7105", "HQ_INSTANCE_ID": "1", "ELM_RUN_DATE": "2026-10-17"}
    second = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm=again)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "reused (made by an earlier start of this hq task)" in second.stdout
    assert "start 1) in the worker's allocation 7105" in second.stdout
    listed = (cluster.logs / f"runs_{KEY}.txt").read_text(encoding="utf-8")            # both starts, one list
    assert "filter/2026-10-16_m_t-complete" in listed and "filter/2026-10-17_m_t-complete" in listed
    published = cluster.remote_files()
    assert f"{RUNS}/2026-10-16_m_t-complete/run.json" in published and f"{RUNS}/2026-10-17_m_t-complete/run.json" in published
    assert not cluster.snapshot(KEY).exists() and cluster.calls() == []


def test_an_hq_task_whose_command_ends_with_a_run_left_open_ends_as_failed(cluster):
    p = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "0", slurm=TASK)
    assert p.returncode == 3, p.stdout + p.stderr                         # hq shows FAILED, not FINISHED
    assert "hq does not start a task that ended again" in p.stdout        # stderr joins the one log
    assert "--run-date 2026-10-16" in p.stdout and "filter/2026-10-16_m_t-partial" in p.stdout
    assert p.stderr == "" and cluster.calls() == []
    assert f"{RUNS}/2026-10-16_m_t-partial/run.json" not in cluster.remote_files()     # a partial run is not published
    sbatch = {k: v for k, v in TASK.items() if k != "ELM_JOB_KEY"}                     # the same command as an sbatch job
    assert cluster.run("scripts/cluster/job.sh", STAGE, "partial", "0", slurm=sbatch).returncode == 0


def test_the_backup_of_an_hq_task_runs_at_its_end_whatever_the_command_s_outcome(cluster):
    cluster.push_from_laptop("scripts/offsite/backup.py", RECORDER)
    task = {**TASK, **cluster.submitted(), "ELM_BACKUP": "1"}
    p = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm=task)
    assert p.returncode == 0, p.stdout + p.stderr
    assert cluster.calls() == [f"backup --runs-file {cluster.logs}/runs_{KEY}.txt"]
    assert f"{RUNS}/2026-10-16_m_t-complete/run.json" in cluster.remote_files()        # published before the backup ran
    cluster.stub_log.unlink()
    failed = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "1", slurm={**task, "ELM_JOB_KEY": KEY + "b"})
    assert failed.returncode == 1                                         # a Python error: the task fails, and the
    assert cluster.calls() == [f"backup --runs-file {cluster.logs}/runs_{KEY}b.txt"]   # backup still gets its list
    cluster.stub_log.unlink()
    no_backup = {k: v for k, v in task.items() if k != "ELM_BACKUP"}      # submit.sh --hq --no-backup
    p = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0",
                    slurm={**no_backup, "ELM_JOB_KEY": KEY + "c", "ELM_RUN_DATE": "2026-10-17"})
    assert p.returncode == 0, p.stdout + p.stderr
    assert cluster.calls() == []


def test_a_failed_backup_is_reported_and_the_task_still_ends_well(cluster):
    cluster.push_from_laptop("scripts/offsite/backup.py", "import sys\nsys.exit(2)\n")   # e.g. another backup held the claim
    p = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm={**TASK, **cluster.submitted(), "ELM_BACKUP": "1"})
    assert p.returncode == 0, p.stdout + p.stderr
    assert "the backup to Hugging Face did not go through" in p.stdout and "code snapshot removed" in p.stdout


def test_an_experiment_s_hq_task_backs_up_with_the_core_s_script(cluster):
    cluster.push_from_laptop("core/scripts/backup.py", RECORDER)
    task = {**TASK, **cluster.submitted(), "ELM_BACKUP": "1", "ELM_EXPERIMENT": EXP,
            "ELM_COMMIT": cluster.git("log", "-1", "--format=%H", "--", *EXP_CODE_PATHS.split())}
    p = cluster.run("scripts/cluster/job.sh", EXP_STAGE, "complete", "0", slurm=task)
    assert p.returncode == 0, p.stdout + p.stderr
    assert cluster.calls() == [f"backup --experiment {EXP} --runs-file {cluster.logs}/runs_{KEY}.txt"]
    assert f"{EXP}/data/runs/sample/2026-10-16_m_t-complete/run.json" in cluster.remote_files()
