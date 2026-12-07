"""job.sh, the body of every cluster job, on a stand-in cluster (conftest.py): each job runs the code of the commit it
was submitted from, from its own snapshot (a git worktree in ~/elm_jobs/<job id>, without data/), and writes its
results into the clone's data/; a pull into the clone meanwhile changes nothing under it. python must import elm
from the snapshot (the login shell's PYTHONPATH points at an old copy), and the command's exit status decides what
happens to the waiting tasks of a chain (scancel is a stand-in that records its calls) and to the snapshot; the job
always publishes and ends with a read-only check that GitHub is reachable. A packed shard job (submit.sh --shards N
--pack) runs the command N times at once, one per GPU, and decides the chain and the publish once from the N statuses."""

import os

from .conftest import EXP, EXP_CODE_PATHS, EXP_STAGE

ARRAY = {"SLURM_JOB_ID": "1001", "SLURM_ARRAY_JOB_ID": "1000", "SLURM_ARRAY_TASK_ID": "1",
         "SLURM_ARRAY_TASK_MAX": "2", "SLURM_JOB_NAME": "t"}
TASK2 = {**ARRAY, "SLURM_JOB_ID": "1002", "SLURM_ARRAY_TASK_ID": "2"}
CANCEL = "scancel --state=PENDING 1000"
STAGE = "scripts/fake/run.py"
RUNS = "data/runs/filter"
# a packed shard job (submit.sh --shards 3 --pack): ELM_PACK=3 and the 3 GPUs Slurm gave it; a single job and a chain
PACKED = {"SLURM_JOB_ID": "3001", "SLURM_JOB_NAME": "t", "ELM_PACK": "3", "CUDA_VISIBLE_DEVICES": "0,1,2"}
PACKED_CHAIN = {**ARRAY, "ELM_PACK": "3", "CUDA_VISIBLE_DEVICES": "0,1,2"}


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


def test_a_packed_job_runs_its_shards_at_once_one_per_gpu_and_publishes_them_once(cluster):
    """submit.sh --shards 3 --pack: job.sh starts the command 3 times at once (the stand-in stage waits until all 3
    have started), each with --shard K/3 on the K-th GPU of the job and its own log; the runs the 3 processes wrote
    are listed once for the job, which publishes them together and, a single job, cancels nothing."""
    p = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm=PACKED)
    assert p.returncode == 0, p.stdout + p.stderr
    refs = [f"filter/2026-10-16_m_t-complete.shard{k}of3" for k in (1, 2, 3)]
    for k, ref in enumerate(refs, 1):
        log = (cluster.logs / f"t_shard{k}_3001.log").read_text(encoding="utf-8")
        assert f"shard {k}/3 on gpu {k - 1}" in log and "stage: config" in log
        assert f"job.sh: shard {k}/3 ended with exit status 0" in p.stdout and f"data/runs/{ref}/run.json" in cluster.remote_files()
    assert (cluster.logs / "runs_3001.txt").read_text(encoding="utf-8").split() == refs
    assert p.stdout.count("runs committed:") == 1 and "not complete" not in p.stdout
    assert "code snapshot removed" in p.stdout and cluster.calls() == []


def test_a_packed_job_of_listed_shards_runs_shard_k_of_n_on_each_gpu(cluster):
    """submit.sh --shards 6 --pack --only-shards 4,5,6 (AICR, 2026-12-07: 16 shards of the 72B run on two 8-card nodes):
    the job's 3 GPUs run shards 4, 5 and 6 of 6, each with its own log and run folder, listed once for the job."""
    p = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0",
                    slurm={**PACKED, "ELM_PACK_SHARDS": "4:5:6", "ELM_PACK_OF": "6"})
    assert p.returncode == 0, p.stdout + p.stderr
    refs = [f"filter/2026-10-16_m_t-complete.shard{k}of6" for k in (4, 5, 6)]
    for gpu, (k, ref) in enumerate(zip((4, 5, 6), refs)):
        log = (cluster.logs / f"t_shard{k}_3001.log").read_text(encoding="utf-8")
        assert f"shard {k}/6 on gpu {gpu}" in log
        assert f"job.sh: shard {k}/6 ended with exit status 0" in p.stdout and f"data/runs/{ref}/run.json" in cluster.remote_files()
    assert (cluster.logs / "runs_3001.txt").read_text(encoding="utf-8").split() == refs
    bad = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0",
                      slurm={**PACKED, "ELM_PACK_SHARDS": "4:5:7", "ELM_PACK_OF": "6"})
    assert bad.returncode == 1 and "shard 7 is not one of 1..6" in bad.stderr and "started on GPU" not in bad.stdout


def test_a_python_error_in_one_shard_of_a_packed_chain_cancels_the_waiting_tasks(cluster):
    """Shard 1 ends, shard 2 fails with a Python error, shard 3 is killed: the error decides (every waiting task would
    fail the same way), its last log lines reach the job log, the job ends with its status and still publishes once."""
    p = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "0,1,kill", slurm=PACKED_CHAIN)
    assert p.returncode == 1 and cluster.calls() == [CANCEL]
    assert "shard 2/3 ended with exit status 1" in p.stdout and "shard 3/3 ended with exit status 143" in p.stdout
    assert "  shard 2 | shard 2/3 on gpu 1" in p.stderr and (cluster.logs / "t_shard2_1000_1.log").is_file()
    assert "python failed with exit status 1" in p.stderr and p.stdout.count("runs committed:") == 1
    assert "kept for a look at the failure" in p.stdout


def test_a_packed_task_whose_shards_were_all_killed_keeps_the_waiting_tasks(cluster):
    p = cluster.run("scripts/cluster/job.sh", STAGE, "partial", "kill", slurm=PACKED_CHAIN)
    assert p.returncode == 143 and cluster.calls() == [] and "python was killed (exit 143" in p.stdout
    assert "kept for the next task of the chain" in p.stdout and cluster.snapshot("1000").is_dir()


def test_a_packed_job_that_sees_fewer_gpus_than_shards_stops_before_anything_runs(cluster):
    p = cluster.run("scripts/cluster/job.sh", STAGE, "complete", "0", slurm={**PACKED, "CUDA_VISIBLE_DEVICES": "0,1"})
    assert p.returncode == 1 and "STOP" in p.stderr and "needs 3 GPUs and sees 2" in p.stderr
    assert not cluster.jobs.exists() and not (cluster.clone / "data" / "runs").exists() and cluster.calls() == []


# ── an experiment's job (ELM_EXPERIMENT, set by submit.sh for a script in a registered folder) ─────────────────

def experiment_job(cluster) -> dict:
    """The variables submit.sh hands an experiment's job: its experiment and its own code commit (core/ and the folder)."""
    return {**ARRAY, "ELM_EXPERIMENT": EXP,
            "ELM_COMMIT": cluster.git("log", "-1", "--format=%H", "--", *EXP_CODE_PATHS.split())}


def test_an_experiment_s_job_imports_the_core_and_the_experiment_from_the_snapshot_and_writes_into_the_clone(cluster):
    p = cluster.run("scripts/cluster/job.sh", EXP_STAGE, "complete", "0", slurm=experiment_job(cluster))
    assert p.returncode == 0, p.stdout + p.stderr
    snap = os.path.join(os.path.realpath(cluster.jobs), "1000")
    assert f"shared_core: {snap}/core/src/shared_core/__init__.py" in p.stdout
    assert f"{EXP}: {snap}/{EXP}/src/{EXP}/__init__.py" in p.stdout
    assert f"experiment stage: data {os.path.realpath(cluster.clone / EXP)} | core config {snap}/core/config" in p.stdout
    run = f"{EXP}/data/runs/sample/2026-10-16_m_t-complete"
    assert (cluster.clone / run / "run.json").is_file() and f"{run}/run.json" in cluster.remote_files()   # core's push
    assert "sample/2026-10-16_m_t-complete" in (cluster.logs / "runs_1000.txt").read_text(encoding="utf-8")
    assert cluster.calls() == [CANCEL] and "every run it wrote is complete" in p.stdout
    assert "code snapshot removed" in p.stdout and not cluster.snapshot("1000").exists()


def test_an_experiment_s_snapshot_has_no_data_of_the_core_or_the_experiments(cluster):
    p = cluster.run("scripts/cluster/job.sh", EXP_STAGE, "partial", "0", slurm=experiment_job(cluster))   # the snapshot stays
    assert p.returncode == 0, p.stdout + p.stderr
    snap = cluster.snapshot("1000")
    assert (snap / EXP / "src" / EXP).is_dir() and (snap / "core" / "src" / "shared_core").is_dir()
    assert not (snap / "data").exists() and not (snap / EXP / "data").exists() and not (snap / "core" / "data").exists()
    assert (cluster.clone / EXP / "data" / "inputs" / "copied.txt").is_file()              # the clone keeps them


def test_an_experiment_s_job_stops_when_python_imports_shared_core_from_another_copy(cluster):
    decoy = cluster.root / "old_core"
    (decoy / "shared_core").mkdir(parents=True)
    (decoy / "shared_core" / "__init__.py").write_text('"""An old copy."""\n', encoding="utf-8")
    cluster.python_imports_elm_from(decoy, first=True)               # shadows the snapshot's core/src
    p = cluster.run("scripts/cluster/job.sh", EXP_STAGE, "complete", "0", slurm=experiment_job(cluster))
    assert p.returncode == 1 and "python imports shared_core from" in p.stderr and "not from the snapshot" in p.stderr
    assert cluster.calls() == []


def test_an_unregistered_experiment_stops(cluster):
    p = cluster.run("scripts/cluster/job.sh", EXP_STAGE, "complete", "0", slurm={**experiment_job(cluster), "ELM_EXPERIMENT": "other"})
    assert p.returncode == 1 and "ELM_EXPERIMENT=other is not in the snapshot's experiments.txt" in p.stderr
    assert cluster.calls() == []
