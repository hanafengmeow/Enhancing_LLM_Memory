"""submit.sh on a stand-in cluster (conftest.py): more than 8 hours is refused (Slurm would keep the job pending for
ever); --gpu picks the H200 or the 80 GB A100; the job gets the clone's commit for its snapshot and works in the
snapshots' folder, not in the clone. The sync before a submission is plain git only (a login node never runs our
Python: user, 2026-10-15): fetch, refuse on uncommitted code or complete run folders, push the clone's own commits,
fast-forward to GitHub; refuse when both sides have new commits (sync.sh rebases in a CPU job); a push that fails
for another reason still lets the job go (the clone has GitHub's code), while a failed fetch stops the submission."""

import json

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


def test_more_than_eight_hours_is_refused(cluster):
    p = cluster.run("scripts/cluster/submit.sh", "--hours", "9", STAGE, "complete", "0")
    assert p.returncode == 2 and "at most 8 hours" in p.stderr and cluster.calls() == []


def test_the_sync_fast_forwards_to_github_s_new_code_with_git_alone(cluster):
    cluster.python_records_calls()                                       # any python call shows up in calls()
    new = cluster.push_from_laptop("src/elm/new.py", "X = 1\n", pull=False)
    assert cluster.git("rev-parse", "HEAD") != new
    p = submit(cluster)
    assert p.returncode == 0, p.stdout + p.stderr
    assert cluster.git("rev-parse", "HEAD") == new and "pulled 1 commit(s)" in p.stdout
    (call,) = cluster.calls()                                            # sbatch only: no python ran
    assert call.startswith("sbatch --partition=gpu") and f"ELM_HEAD={new}" in call


def test_the_sync_refuses_complete_runs_nobody_committed_and_ignores_runs_being_written(cluster):
    cluster.python_records_calls()
    finished_run(cluster, "steer/2026-10-16_m_screen", status="started")   # a job is writing it: fine
    p = submit(cluster)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "still being written by jobs, not committed (fine): steer/2026-10-16_m_screen" in p.stdout
    assert len(cluster.calls()) == 1
    finished_run(cluster)                                                # complete, and its job's publish failed
    p = submit(cluster)
    assert p.returncode == 1 and "nothing was submitted" in p.stderr
    assert "complete runs in" in p.stderr and "data/runs/gap/2026-10-16_m_cand" in p.stderr and "sync.sh" in p.stderr
    assert len(cluster.calls()) == 1 and cluster.git("status", "--porcelain", "--untracked-files=no") == ""


def test_the_sync_pushes_the_clone_s_own_commits(cluster):
    cluster.python_records_calls()
    head = committed_run(cluster)
    p = submit(cluster)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "pushed 1 commit(s)" in p.stdout and cluster.git("rev-parse", "origin/main") == head
    assert "data/runs/gap/2026-10-16_m_cand/run.json" in cluster.remote_files()
    assert len(cluster.calls()) == 1 and cluster.calls()[0].startswith("sbatch ")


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
    assert len(cluster.calls()) == 1 and cluster.calls()[0].startswith("sbatch --partition=gpu")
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
    lines = [ln for ln in dry.stdout.splitlines() if ln.startswith("sbatch ")]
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
    calls = cluster.calls()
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
    lines = [ln for ln in dry.stdout.splitlines() if ln.startswith("sbatch ")]
    assert len(lines) == 3
    for k, line in enumerate(lines[:2], 1):
        assert "--array=1-3%1" in line and f"--output={cluster.logs}/full_shard{k}_%A_%a.log" in line and f"--shard {k}/2" in line
    assert "--dependency=afterany:dry:dry" in lines[2] and lines[2].endswith("--merge-shards 2")
    assert "--time=08:00:00" in lines[2]                                          # the merge of a chain: the shards' limit
    one = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "2", STAGE, "complete", "0")
    assert "--dependency=afterok:dry:dry" in one.stdout and "--array" not in one.stdout       # without --chain: as before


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
    lines = [ln for ln in two.stdout.splitlines() if ln.startswith("sbatch ")]
    assert all("--dependency=afterok:7 " in ln for ln in lines[:2]) and "--dependency=afterok:dry:dry" in lines[2]
    bad = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--after", "abc", STAGE, "complete", "0")
    assert bad.returncode == 2 and "--after needs job ids" in bad.stderr


def test_pack_submits_one_job_with_n_gpus_and_the_merge(cluster):
    """--shards 4 --pack: ONE job with 4 GPUs (job.sh runs the 4 shard commands in it: ELM_PACK=4) instead of 4 jobs, as
    a shard ending in a job of its own let Research Computing's epilog kill the shards next to it; RAM and CPUs are 4 x
    job.sh's 48G and 4; the merge as for --shards. With --chain 8 it is one array: 8 jobs of the QOS limit, not 32."""
    dry = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "4", "--pack", "--gpu", "a100", STAGE, "complete", "0")
    assert dry.returncode == 0, dry.stdout + dry.stderr
    gpu, merge = [ln for ln in dry.stdout.splitlines() if ln.startswith("sbatch ")]
    assert "--gres=gpu:a100:4 --constraint=a100@80g --time=8:00:00 --mem=192G --cpus-per-task=16 " in gpu
    assert "ELM_PACK=4" in gpu and f"--output={cluster.logs}/%x_%j.log" in gpu and gpu.endswith(f"job.sh {STAGE} complete 0")
    assert "--dependency=afterok:dry " in merge and "ELM_PACK" not in merge and merge.endswith("complete 0 --merge-shards 4")
    chain = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "4", "--pack", "--chain", "8", "--mem", "300G", STAGE, "complete", "0")
    gpu, merge = [ln for ln in chain.stdout.splitlines() if ln.startswith("sbatch ")]
    assert "--gres=gpu:h200:4 " in gpu and "--mem=300G --cpus-per-task=16 " in gpu and "--array=1-8%1" in gpu
    assert f"--output={cluster.logs}/%x_%A_%a.log" in gpu and "--dependency=afterany:dry " in merge
    stub = cluster.root / "bin" / "sbatch"          # submitted for real; the stand-in records the ELM_PACK a job inherits
    stub.write_text('#!/bin/sh\necho "sbatch ELM_PACK=${ELM_PACK:-none} $*" >> "$STUB_LOG"\necho "Submitted batch job 4243"\n', encoding="utf-8")
    cluster.env["ELM_PACK"] = "4"                    # a stray one in the login shell (--export=ALL) reaches no job
    p = cluster.run("scripts/cluster/submit.sh", "--no-sync", "--shards", "2", "--pack", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    gpu, merge = cluster.calls()
    assert gpu.startswith("sbatch ELM_PACK=none --partition=gpu --gres=gpu:h200:2 ") and ",ELM_PACK=2 " in gpu
    assert merge.startswith("sbatch ELM_PACK=none --partition=short") and "--dependency=afterok:4243 " in merge
    assert "packed shards: 4243, one job running 2 shards at once" in p.stdout


def test_pack_refusals(cluster):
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
    assert p.returncode == 0 and p.stdout.count("sbatch ") == 1


def test_a_job_gets_the_clone_s_commit_and_works_outside_the_clone(cluster):
    p = cluster.run("scripts/cluster/submit.sh", "--hours", "1", "--no-sync", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    (call,) = cluster.calls()
    head = cluster.git("rev-parse", "HEAD")
    assert f"ELM_HEAD={head}" in call and f"ELM_JOBS={cluster.jobs}" in call
    assert f"--chdir={cluster.jobs} " in call and cluster.jobs.is_dir()   # squeue shows it outside the clone


def test_mem_goes_to_sbatch_and_the_default_stays_job_sh_s(cluster):
    default = cluster.run("scripts/cluster/submit.sh", "--dry-run", STAGE, "complete", "0")
    assert default.returncode == 0 and "--mem" not in default.stdout                   # job.sh's #SBATCH --mem=48G applies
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
    gpu, checks = [ln for ln in dry.stdout.splitlines() if ln.startswith("sbatch ")]
    assert "--partition=gpu" in gpu and "--gres=gpu:a100:1" in gpu and "--mem=64G" in gpu and f"--output={cluster.logs}/%x_%j.log" in gpu
    assert gpu.endswith(f"job.sh {STAGE} complete 0 --no-checks") and "--dependency" not in gpu
    assert checks.startswith("sbatch --partition=short --time=02:00:00 --cpus-per-task=4 --mem=16G") and "--gres" not in checks
    assert "ELM_GPU=none" in checks and "--dependency=afterok:dry" in checks and "--kill-on-invalid-dep=yes" in checks
    assert f"--output={cluster.logs}/v3-caa_checks_%j.log" in checks and checks.endswith(f"job.sh {STAGE} complete 0 --checks-only")
    assert all("--job-name=v3-caa" in ln and f"--chdir={cluster.jobs}" in ln for ln in (gpu, checks)) and cluster.calls() == []
    p = cluster.run("scripts/cluster/submit.sh", "--no-sync", "--checks-job", "--chain", "2", "--name", "v3-caa", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    calls = cluster.calls()
    assert len(calls) == 2 and "--array=1-2%1" in calls[0] and calls[0].endswith("--no-checks")
    assert "--dependency=afterok:4243" in calls[1] and calls[1].endswith("--checks-only")
    assert "gpu job: 4243" in p.stdout and "checks: 4244 after it" in p.stdout
    for args, msg in ((["--checks-job", "--shards", "2"], "do not go together"), (["--checks-job", STAGE, "--no-checks"], "leave them out")):
        p = cluster.run("scripts/cluster/submit.sh", "--dry-run", *args, *([] if STAGE in args else [STAGE]), "complete", "0")
        assert p.returncode == 2 and msg in p.stderr
