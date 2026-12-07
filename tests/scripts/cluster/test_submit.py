"""submit.sh on a stand-in cluster (conftest.py): the sbatch options it builds. More than 8 hours is refused (Slurm
would keep the job pending for ever); --gpu picks the H200, the 80 GB A100 or a CPU job; shards, packed shards,
chains, --after and the checks job; the job gets the clone's commit for its snapshot and works in the snapshots'
folder, not in the clone. The sync before a submission: test_submit_sync.py."""

STAGE = "scripts/fake/run.py"


def jobs(out: str) -> list[str]:
    """The experiment's sbatch commands printed by --dry-run, without the backup job (test_the_backup_job_...)."""
    return [ln for ln in out.splitlines() if ln.startswith("sbatch ") and "_backup_" not in ln]


def job_calls(cluster) -> list[str]:
    """The stand-in's calls, without the backup job's sbatch."""
    return [c for c in cluster.calls() if "_backup_" not in c]


def test_more_than_eight_hours_is_refused(cluster):
    p = cluster.run("scripts/cluster/submit.sh", "--hours", "9", STAGE, "complete", "0")
    assert p.returncode == 2 and "at most 8 hours" in p.stderr and cluster.calls() == []


def test_the_gpu_option_builds_the_sbatch_arguments(cluster):
    a100 = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--gpu", "a100", STAGE, "complete", "0")
    assert a100.returncode == 0, a100.stdout + a100.stderr
    assert "--gres=gpu:a100:1 --constraint=a100@80g " in a100.stdout and "ELM_GPU=a100" in a100.stdout
    default = cluster.run("scripts/cluster/submit.sh", "--dry-run", STAGE, "complete", "0")
    assert "--gres=gpu:h200:1 " in default.stdout and "ELM_GPU=h200" in default.stdout
    assert "constraint" not in default.stdout
    wrong = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--gpu", "v100", STAGE, "complete", "0")
    assert wrong.returncode == 2 and "h200, a100 or none" in wrong.stderr and cluster.calls() == []


def test_gpu_none_is_a_cpu_job_on_partition_short(cluster):
    cpu = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--gpu", "none", "--hours", "2", STAGE, "complete", "0")
    assert cpu.returncode == 0, cpu.stdout + cpu.stderr
    assert "--partition=short --time=2:00:00 " in cpu.stdout and "--gres" not in cpu.stdout and "ELM_GPU=none" in cpu.stdout
    refused = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--gpu", "none", "--checks-job", STAGE, "complete", "0")
    assert refused.returncode == 2 and "no GPU job" in refused.stderr


def test_shards_submit_n_gpu_jobs_at_once_and_a_dependent_merge_job(cluster):
    """--shards 3: three sbatch calls with --shard K/3 (no dependency between them: they run at the same time) and
    a fourth, a CPU job on partition short that waits for all three (afterok) and runs --merge-shards 3; each has
    its own log name. --dry-run prints the four commands."""
    dry = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "3", "--name", "v3-measure", STAGE, "complete", "0")
    assert dry.returncode == 0, dry.stdout + dry.stderr
    lines = jobs(dry.stdout)
    assert len(lines) == 4 and cluster.calls() == []
    for k, line in enumerate(lines[:3], 1):
        assert "--partition=gpu" in line and "--gres=gpu:h200:1" in line and f"--shard {k}/3" in line
        assert f"--output={cluster.logs}/v3-measure_shard{k}_%j.log" in line and "--dependency" not in line
        assert line.endswith(f"job.sh {STAGE} complete 0 --shard {k}/3")
    merge = lines[3]
    assert "--partition=short" in merge and "--gres" not in merge and "ELM_GPU=none" in merge
    assert "--dependency=afterok:dry:dry:dry" in merge and "--kill-on-invalid-dep=yes" in merge
    assert f"--output={cluster.logs}/v3-measure_merge_%j.log" in merge and merge.endswith(f"job.sh {STAGE} complete 0 --merge-shards 3")
    assert all("--job-name=v3-measure" in ln and f"--chdir={cluster.jobs}" in ln and "ELM_RUN_DATE=" in ln for ln in lines)
    # submitted for real (the stand-in sbatch answers 4243, 4244, ...): the merge waits for the three shard ids
    p = cluster.run("scripts/cluster/submit.sh", "--no-sync", "--shards", "3", "--gpu", "a100", "--name", "v3-measure", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    calls = job_calls(cluster)
    assert len(calls) == 4 and all(c.startswith("sbatch --partition=gpu --gres=gpu:a100:1") for c in calls[:3])
    assert "--dependency=afterok:4243:4244:4245" in calls[3] and calls[3].startswith("sbatch --partition=short")
    assert "shards: 4243 4244 4245" in p.stdout and "merge: 4246 after all of them" in p.stdout


def test_shards_that_are_chains_wait_for_every_task_before_the_merge(cluster):
    """--shards 2 --chain 3 (the full design: hundreds of GPU hours a shard): each shard is a job array of 3 tasks run one
    after the other (--array=1-3%1, logs per task), and the merge waits for every task to end (afterany: a chain's waiting
    tasks are cancelled once its run is complete, so afterok would never hold)."""
    dry = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "2", "--chain", "3", "--gpu", "a100", "--name", "full",
                      STAGE, "complete", "0")
    assert dry.returncode == 0, dry.stdout + dry.stderr
    lines = jobs(dry.stdout)
    assert len(lines) == 3
    for k, line in enumerate(lines[:2], 1):
        assert "--array=1-3%1" in line and f"--output={cluster.logs}/full_shard{k}_%A_%a.log" in line and f"--shard {k}/2" in line
    assert "--dependency=afterany:dry:dry" in lines[2] and lines[2].endswith("--merge-shards 2")
    assert "--time=08:00:00" in lines[2]                                          # the merge of a chain: the shards' limit
    one = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "2", STAGE, "complete", "0")
    assert "--dependency=afterok:dry:dry" in one.stdout and "--array" not in one.stdout       # without --chain: as before


def test_only_shards_submits_the_named_shards_and_the_last_wave_carries_the_merge(cluster):
    """--shards 4 --only-shards 1,2,3 (wave 2 of a gpu-short run while shard 4's wave 1 still runs, 2026-10-31): the
    three shard commands exactly as --shards 4 gives them, no merge and no backup, and the 6 tasks counted against the
    limit of 8, not 8; the submission of shard 4 with --merge-after 11 (the earlier shards' ids) queues the merge, which
    waits for its own shard and for 11 (afterany), and the backup after it. Listing all N is a plain --shards N."""
    base = ["--partition", "gpu-short", "--hours", "2", "--chain", "2", "--shards", "4", "--name", "t13"]
    full = jobs(cluster.run("scripts/cluster/submit.sh", "--dry-run", *base, STAGE, "complete", "0").stdout)
    first = cluster.run("scripts/cluster/submit.sh", "--dry-run", *base, "--only-shards", "1,2,3", STAGE, "complete", "0")
    assert first.returncode == 0, first.stdout + first.stderr
    assert first.stdout.splitlines() == full[:3] and "_backup_" not in first.stdout and "merge" not in first.stdout
    last = cluster.run("scripts/cluster/submit.sh", "--dry-run", *base, "--only-shards", "4", "--merge-after", "11:12",
                       STAGE, "complete", "0")
    lines = last.stdout.splitlines()
    assert lines[0] == full[3] and len(lines) == 3 and "_backup_" in lines[2]
    # (--dry-run prints with printf %q, which escapes the comma; sbatch gets it plain, below)
    assert lines[1] == full[4].replace("--dependency=afterany:dry:dry:dry:dry", "--dependency=afterany:dry\\,afterany:11:12")
    every = cluster.run("scripts/cluster/submit.sh", "--dry-run", *base, "--only-shards", "4,3,2,1", STAGE, "complete", "0")
    assert len(jobs(every.stdout)) == 5 and "--merge-shards 4" in every.stdout
    # the QOS count is the shards submitted: 3 x 3 tasks are refused, 2 x 3 are not
    over = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "4", "--chain", "3", "--only-shards", "1,2,3",
                       STAGE, "complete", "0")
    assert over.returncode == 2 and "9 GPU tasks" in over.stderr
    assert cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "4", "--chain", "3", "--only-shards", "1,2",
                       STAGE, "complete", "0").returncode == 0
    # submitted for real: the note names the ids the last wave gives --merge-after
    p = cluster.run("scripts/cluster/submit.sh", "--no-sync", *base, "--only-shards", "2,3", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    assert len(cluster.calls()) == 2 and "merge: none, no backup" in p.stdout and "--merge-after 4243:4244" in p.stdout
    p = cluster.run("scripts/cluster/submit.sh", "--no-sync", *base, "--only-shards", "1,4", "--merge-after", "4243:4244",
                    STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    merge = cluster.calls()[4]
    assert "--dependency=afterany:4245:4246,afterany:4243:4244 " in merge and merge.endswith("--merge-shards 4")
    assert "_backup_" in cluster.calls()[5] and "after all of them and 4243:4244" in p.stdout


def test_only_shards_refusals(cluster):
    for args, msg in ((["--only-shards", "1"], "--only-shards needs --shards N"),
                      (["--shards", "4", "--only-shards", "5"], "shard 5 is not one of 1..4"),
                      (["--shards", "4", "--only-shards", "0"], "shard 0 is not one of 1..4"),
                      (["--shards", "4", "--only-shards", "2,2"], "names shard 2 twice"),
                      (["--shards", "4", "--only-shards", "1-3"], "shard numbers joined by ','"),
                      (["--shards", "2", "--pack", "--only-shards", "1"], "needs at least 2 shards"),
                      (["--shards", "4", "--merge-after", "7"], "--merge-after goes with --only-shards"),
                      (["--shards", "4", "--only-shards", "4", "--merge-after", "7,8"], "--merge-after needs job ids")):
        p = cluster.run("scripts/cluster/submit.sh", "--dry-run", *args, STAGE, "complete", "0")
        assert p.returncode == 2 and msg in p.stderr, (args, p.stderr)
    assert cluster.calls() == []


def test_more_gpu_tasks_than_the_qos_allows_are_refused_and_a_failed_sbatch_cancels_the_rest(cluster):
    """Partition gpu's QOS takes 8 submitted jobs per user, every chain task counted (env.sh ELM_GPU_MAX_SUBMIT): 4
    shards x 3 tasks are refused before anything is submitted; when sbatch fails half-way (another limit), the jobs
    already submitted are cancelled, so no shard runs without its merge."""
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "4", "--chain", "3", STAGE, "complete", "0")
    assert p.returncode == 2 and "exceed partition gpu's limit of 8" in p.stderr and cluster.calls() == []
    assert cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "4", "--chain", "2", STAGE, "complete", "0").returncode == 0
    stub = cluster.root / "bin" / "sbatch"                # the third sbatch call fails
    stub.write_text('#!/bin/sh\necho "sbatch $*" >> "$STUB_LOG"\nn=$(grep -c "^sbatch" "$STUB_LOG")\n'
                    '[ "$n" -lt 3 ] || { echo "sbatch: error: QOSMaxSubmitJobPerUserLimit" >&2; exit 1; }\n'
                    'echo "Submitted batch job $((4242 + n))"\n', encoding="utf-8")
    p = cluster.run("scripts/cluster/submit.sh", "--no-sync", "--shards", "3", STAGE, "complete", "0")
    assert p.returncode == 1 and "cancelled the jobs already submitted: 4243 4244" in p.stderr
    assert any(c.startswith("scancel 4243 4244") for c in cluster.calls())


def test_after_makes_the_job_wait_for_others(cluster):
    """--after 11184546:11184547: the job starts only when both ended well (afterok) and is removed when one failed;
    a merge job still waits for its own shards only; anything but job ids is refused."""
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--gpu", "none", "--hours", "2", "--after", "11184546:11184547",
                    STAGE, "complete", "0")
    assert p.returncode == 0 and "--dependency=afterok:11184546:11184547 --kill-on-invalid-dep=yes" in p.stdout
    two = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "2", "--after", "7", STAGE, "complete", "0")
    lines = jobs(two.stdout)
    assert all("--dependency=afterok:7 " in ln for ln in lines[:2]) and "--dependency=afterok:dry:dry" in lines[2]
    bad = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--after", "abc", STAGE, "complete", "0")
    assert bad.returncode == 2 and "--after needs job ids" in bad.stderr


def test_pack_submits_one_job_with_n_gpus_and_the_merge(cluster):
    """--shards 4 --pack: ONE job with 4 GPUs (job.sh runs the 4 shard commands in it: ELM_PACK=4) instead of 4 jobs, as
    a shard ending in a job of its own let Research Computing's epilog kill the shards next to it; RAM and CPUs are 4 x
    job.sh's 48G and 4; the merge as for --shards. With --chain 8 it is one array: 8 jobs of the QOS limit, not 32.
    (On a QOS that allows several GPUs per job; partition gpu allows 1: test_pack_is_refused_where_a_job_gets_one_gpu.)"""
    cluster.env["ELM_GPU_MAX_PER_JOB"] = "4"
    dry = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "4", "--pack", "--gpu", "a100", STAGE, "complete", "0")
    assert dry.returncode == 0, dry.stdout + dry.stderr
    gpu, merge = jobs(dry.stdout)
    assert "--gres=gpu:a100:4 --constraint=a100@80g --time=8:00:00 --mem=192G --cpus-per-task=16 " in gpu
    assert "ELM_PACK=4" in gpu and f"--output={cluster.logs}/%x_%j.log" in gpu and gpu.endswith(f"job.sh {STAGE} complete 0")
    assert "--dependency=afterok:dry " in merge and "ELM_PACK" not in merge and merge.endswith("complete 0 --merge-shards 4")
    chain = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "4", "--pack", "--chain", "8", "--mem", "300G", STAGE, "complete", "0")
    gpu, merge = jobs(chain.stdout)
    assert "--gres=gpu:h200:4 " in gpu and "--mem=300G --cpus-per-task=16 " in gpu and "--array=1-8%1" in gpu
    assert f"--output={cluster.logs}/%x_%A_%a.log" in gpu and "--dependency=afterany:dry " in merge
    stub = cluster.root / "bin" / "sbatch"          # submitted for real; the stand-in records the ELM_PACK a job inherits
    stub.write_text('#!/bin/sh\necho "sbatch ELM_PACK=${ELM_PACK:-none} $*" >> "$STUB_LOG"\necho "Submitted batch job 4243"\n', encoding="utf-8")
    cluster.env["ELM_PACK"] = "4"                    # a stray one in the login shell (--export=ALL) reaches no job
    p = cluster.run("scripts/cluster/submit.sh", "--no-sync", "--shards", "2", "--pack", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    gpu, merge = job_calls(cluster)
    assert gpu.startswith("sbatch ELM_PACK=none --partition=gpu --gres=gpu:h200:2 ") and ",ELM_PACK=2 " in gpu
    assert merge.startswith("sbatch ELM_PACK=none --partition=short") and "--dependency=afterok:4243 " in merge
    assert "packed shards: 4243, one job running 2 shards at once" in p.stdout


def test_pack_is_refused_where_a_job_gets_one_gpu(cluster):
    """Partition gpu's QOS allows 1 GPU per job (2026-10-18: the packed steering job 11192222 stayed pending with reason
    QOSMaxGRESPerJob), so --pack is refused before anything is submitted."""
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "4", "--pack", STAGE, "complete", "0")
    assert p.returncode == 2 and "allows 1 GPU per job" in p.stderr and cluster.calls() == []


def test_pack_refusals(cluster):
    cluster.env["ELM_GPU_MAX_PER_JOB"] = "8"                 # a QOS with more GPUs per job than per user
    for args, msg in ((["--pack"], "--pack needs --shards N"), (["--shards", "5", "--pack"], "limit of 4 GPUs per user"),
                      (["--shards", "2", "--pack", "--gpu", "none"], "with --gpu none there is no GPU"),
                      (["--shards", "2", "--pack", "--checks-job"], "do not go together"),
                      (["--shards", "4", "--pack", "--chain", "9"], "limit of 8 submitted jobs")):
        p = cluster.run("scripts/cluster/submit.sh", "--dry-run", *args, STAGE, "complete", "0")
        assert p.returncode == 2 and msg in p.stderr and cluster.calls() == []


def test_shards_refusals(cluster):
    for args, msg in ((["--shards", "1"], "needs a number >= 2"), (["--shards", "x"], "needs a number >= 2")):
        p = cluster.run("scripts/cluster/submit.sh", "--dry-run", *args, STAGE, "complete", "0")
        assert p.returncode == 2 and msg in p.stderr and cluster.calls() == []
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "2", STAGE, "--shard", "1/2")
    assert p.returncode == 2 and "leave them out" in p.stderr
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "2", STAGE, "--merge-shards=2")
    assert p.returncode == 2 and "leave them out" in p.stderr
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", STAGE, "--shard", "1/2")   # without --shards: the user's own business
    assert p.returncode == 0 and len(jobs(p.stdout)) == 1


def test_a_job_gets_the_clone_s_commit_and_works_outside_the_clone(cluster):
    p = cluster.run("scripts/cluster/submit.sh", "--hours", "1", "--no-sync", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    (call,) = job_calls(cluster)
    head = cluster.git("rev-parse", "HEAD")
    assert f"ELM_HEAD={head}" in call and f"ELM_JOBS={cluster.jobs}" in call
    assert f"--chdir={cluster.jobs} " in call and cluster.jobs.is_dir()   # squeue shows it outside the clone


def test_mem_goes_to_sbatch_and_the_default_stays_job_sh_s(cluster):
    default = cluster.run("scripts/cluster/submit.sh", "--dry-run", STAGE, "complete", "0")
    assert default.returncode == 0 and "--mem" not in jobs(default.stdout)[0]          # job.sh's #SBATCH --mem=48G applies
    big = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--mem", "64G", "--chain", "2", STAGE, "complete", "0")
    assert big.returncode == 0, big.stdout + big.stderr
    assert "--time=8:00:00 --mem=64G --job-name=" in big.stdout and "--array=1-2%1" in big.stdout
    wrong = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--mem", "lots", STAGE, "complete", "0")
    assert wrong.returncode == 2 and "such as 64G" in wrong.stderr and cluster.calls() == []
    p = cluster.run("scripts/cluster/submit.sh", "--no-sync", "--mem", "96G", STAGE, "complete", "0")
    assert p.returncode == 0 and "--mem=96G" in cluster.calls()[0] and "| mem: 96G |" in p.stdout


def test_checks_job_submits_the_gpu_job_without_the_checks_and_a_dependent_cpu_job(cluster):
    """--checks-job: the GPU job gets --no-checks, then a CPU job on partition short with --checks-only waits for it
    (afterok); each has its own log name; --dry-run prints both; the flags are not given twice."""
    dry = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--checks-job", "--gpu", "a100", "--mem", "64G", "--name", "v3-caa",
                      STAGE, "complete", "0")
    assert dry.returncode == 0, dry.stdout + dry.stderr
    gpu, checks = jobs(dry.stdout)
    assert "--partition=gpu" in gpu and "--gres=gpu:a100:1" in gpu and "--mem=64G" in gpu and f"--output={cluster.logs}/%x_%j.log" in gpu
    assert gpu.endswith(f"job.sh {STAGE} complete 0 --no-checks") and "--dependency" not in gpu
    assert checks.startswith("sbatch --partition=short --time=02:00:00 --cpus-per-task=4 --mem=16G") and "--gres" not in checks
    assert "ELM_GPU=none" in checks and "--dependency=afterok:dry" in checks and "--kill-on-invalid-dep=yes" in checks
    assert f"--output={cluster.logs}/v3-caa_checks_%j.log" in checks and checks.endswith(f"job.sh {STAGE} complete 0 --checks-only")
    assert all("--job-name=v3-caa" in ln and f"--chdir={cluster.jobs}" in ln for ln in (gpu, checks)) and cluster.calls() == []
    p = cluster.run("scripts/cluster/submit.sh", "--no-sync", "--checks-job", "--chain", "2", "--name", "v3-caa", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    calls = job_calls(cluster)
    assert len(calls) == 2 and "--array=1-2%1" in calls[0] and calls[0].endswith("--no-checks")
    assert "--dependency=afterok:4243" in calls[1] and calls[1].endswith("--checks-only")
    assert "gpu job: 4243" in p.stdout and "checks: 4244 after it" in p.stdout
    for args, msg in ((["--checks-job", "--shards", "2"], "do not go together"), (["--checks-job", STAGE, "--no-checks"], "leave them out")):
        p = cluster.run("scripts/cluster/submit.sh", "--dry-run", *args, *([] if STAGE in args else [STAGE]), "complete", "0")
        assert p.returncode == 2 and msg in p.stderr


def test_gpu_short_takes_jobs_of_at_most_two_hours(cluster):
    """--partition gpu-short (2026-10-19: the same nodes as gpu, its QOS twice the priority, 2 h): the partition and
    the time reach sbatch; more than 2 hours, an unknown partition and a CPU job on it are refused."""
    short = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--partition", "gpu-short", "--hours", "2", "--gpu", "a100", STAGE, "complete", "0")
    assert short.returncode == 0, short.stdout + short.stderr
    assert "--partition=gpu-short --gres=gpu:a100:1 --constraint=a100@80g --time=2:00:00 " in short.stdout
    long = cluster.run("scripts/cluster/submit.sh", "--partition", "gpu-short", "--hours", "3", STAGE, "complete", "0")
    assert long.returncode == 2 and "gpu-short allows at most 2 hours" in long.stderr
    default_hours = cluster.run("scripts/cluster/submit.sh", "--partition", "gpu-short", STAGE, "complete", "0")
    assert default_hours.returncode == 2 and "at most 2 hours" in default_hours.stderr
    wrong = cluster.run("scripts/cluster/submit.sh", "--partition", "multigpu", "--hours", "2", STAGE, "complete", "0")
    assert wrong.returncode == 2 and "gpu or gpu-short or gpu-interactive" in wrong.stderr
    # gpu-interactive (2026-11-12): taken like gpu-short, 2 hours at most
    inter = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--partition", "gpu-interactive", "--hours", "2", STAGE, "complete", "0")
    assert inter.returncode == 0 and "--partition=gpu-interactive --gres=gpu:h200:1 --time=2:00:00 " in inter.stdout, inter.stdout + inter.stderr
    inter_long = cluster.run("scripts/cluster/submit.sh", "--partition", "gpu-interactive", "--hours", "3", STAGE, "complete", "0")
    assert inter_long.returncode == 2 and "gpu-interactive allows at most 2 hours" in inter_long.stderr
    cpu = cluster.run("scripts/cluster/submit.sh", "--partition", "gpu-short", "--hours", "2", "--gpu", "none", STAGE, "complete", "0")
    assert cpu.returncode == 2 and "partition short" in cpu.stderr and cluster.calls() == []
    plain = cluster.run("scripts/cluster/submit.sh", "--dry-run", STAGE, "complete", "0")
    assert "--partition=gpu " in plain.stdout and "--time=8:00:00" in plain.stdout


def test_run_date_continues_a_run_started_on_another_day(cluster):
    """A run folder is named by its first day (ELM_RUN_DATE): resubmitted the next day, the same command would start a
    new run from the first setting (2026-10-19). --run-date gives the job the run's date; a malformed one is refused."""
    again = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--run-date", "2026-10-18", STAGE, "complete", "0")
    assert again.returncode == 0, again.stdout + again.stderr
    assert "ELM_RUN_DATE=2026-10-18" in again.stdout
    bad = cluster.run("scripts/cluster/submit.sh", "--run-date", "18.10.2026", STAGE, "complete", "0")
    assert bad.returncode == 2 and "YYYY-MM-DD" in bad.stderr and cluster.calls() == []


def test_the_backup_job_waits_for_the_last_job_and_backs_up_the_runs_it_listed(cluster):
    """Every GPU submission also queues a CPU job on partition short that starts when the submission's last job ends,
    whatever the outcome (afterany: a chain's array, the merge of shards, the checks job), and runs
    scripts/offsite/backup.py on that job's list of runs (user, 2026-10-20: one backup when a run is complete).
    --no-backup and --gpu none queue none; a backup job that cannot be queued leaves the experiment queued."""
    one = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--chain", "2", "--name", "e5", STAGE, "complete", "0")
    (backup,) = [ln for ln in one.stdout.splitlines() if "_backup_" in ln]
    assert backup.startswith("sbatch --partition=short --time=02:00:00 ") and "--dependency=afterany:dry " in backup
    assert "--job-name=e5_backup" in backup and "ELM_GPU=none" in backup and "--gres" not in backup
    assert backup.endswith(f"job.sh scripts/offsite/backup.py --runs-file {cluster.logs}/runs_dry.txt")
    for args in (["--no-backup"], ["--gpu", "none", "--hours", "1"]):
        p = cluster.run("scripts/cluster/submit.sh", "--dry-run", *args, STAGE, "complete", "0")
        assert p.returncode == 0 and "_backup_" not in p.stdout
    p = cluster.run("scripts/cluster/submit.sh", "--no-sync", "--shards", "2", "--name", "steer", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    calls = cluster.calls()                                       # shards 4243, 4244, merge 4245, backup 4246
    assert len(calls) == 4 and "--dependency=afterany:4245 " in calls[3] and calls[3].endswith("runs_4245.txt")
    assert "backup: 4246 after 4245" in p.stdout
    stub = cluster.root / "bin" / "sbatch"                        # the backup's sbatch fails: nothing is cancelled
    stub.write_text('#!/bin/sh\necho "sbatch $*" >> "$STUB_LOG"\ncase "$*" in *_backup_*) echo "sbatch: error" >&2; exit 1;; esac\n'
                    'echo "Submitted batch job 4300"\n', encoding="utf-8")
    p = cluster.run("scripts/cluster/submit.sh", "--no-sync", STAGE, "complete", "0")
    assert p.returncode == 0 and "the backup job could not be queued" in p.stderr
    assert not any(c.startswith("scancel") for c in cluster.calls())
