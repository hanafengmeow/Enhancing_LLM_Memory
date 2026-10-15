"""submit.sh on a stand-in cluster (conftest.py): more than 8 hours is refused (Slurm would keep the job pending for
ever); --gpu picks the H200 or the 80 GB A100; the job gets the clone's commit for its snapshot and works in the
snapshots' folder, not in the clone; a sync whose push failed after the fetch and the rebase worked lets the job go
(the clone holds GitHub's code), while a sync that could not fetch stops the submission."""

import json

STAGE = "scripts/fake/run.py"


def finished_run(cluster, ref="gap/2026-10-16_m_cand"):
    d = cluster.clone / "data" / "runs" / ref
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"run_id": d.name, "status": "complete"}), encoding="utf-8")
    (d / "results.jsonl").write_text("{}\n", encoding="utf-8")


def test_more_than_eight_hours_is_refused(cluster):
    p = cluster.run("scripts/cluster/submit.sh", "--hours", "9", STAGE, "complete", "0")
    assert p.returncode == 2 and "at most 8 hours" in p.stderr and cluster.calls() == []


def test_a_sync_whose_push_failed_still_submits(cluster):
    hook = cluster.remote / "hooks" / "pre-receive"                     # GitHub refuses the push (too big, say)
    hook.write_text("#!/bin/sh\necho 'refused by the test hook' >&2\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    finished_run(cluster)                                                # results waiting to be pushed
    p = cluster.run("scripts/cluster/submit.sh", "--hours", "1", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "NOT pushed" in p.stdout and "clone has GitHub's code: submitting" in p.stderr
    assert len(cluster.calls()) == 1 and cluster.calls()[0].startswith("sbatch --partition=gpu")
    assert "gap/2026-10-16_m_cand" in cluster.git("log", "-1", "--format=%s")      # committed, waits for the next sync


def test_a_sync_that_could_not_fetch_submits_nothing(cluster):
    cluster.git("remote", "set-url", "origin", str(cluster.root / "no_such_remote.git"))
    p = cluster.run("scripts/cluster/submit.sh", "--hours", "1", STAGE, "complete", "0")
    assert p.returncode == 1 and "nothing was submitted" in p.stderr and cluster.calls() == []


def test_the_gpu_option_builds_the_sbatch_arguments(cluster):
    a100 = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--gpu", "a100", STAGE, "complete", "0")
    assert a100.returncode == 0, a100.stdout + a100.stderr
    assert "--gres=gpu:a100:1 --constraint=a100@80g " in a100.stdout and "ELM_GPU=a100" in a100.stdout
    default = cluster.run("scripts/cluster/submit.sh", "--dry-run", STAGE, "complete", "0")
    assert "--gres=gpu:h200:1 " in default.stdout and "ELM_GPU=h200" in default.stdout
    assert "constraint" not in default.stdout
    wrong = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--gpu", "v100", STAGE, "complete", "0")
    assert wrong.returncode == 2 and "h200 or a100" in wrong.stderr and cluster.calls() == []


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


def test_shards_refusals(cluster):
    for args, msg in ((["--shards", "3", "--chain", "2"], "do not go together"), (["--shards", "1"], "needs a number >= 2"),
                      (["--shards", "x"], "needs a number >= 2")):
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
