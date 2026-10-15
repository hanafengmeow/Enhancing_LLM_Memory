"""submit.sh on a stand-in cluster (conftest.py): more than 8 hours is refused (Slurm would keep the job pending for
ever, and a pending job blocks every sync); a sync whose push failed after the fetch and the rebase worked lets the
job go (the clone holds GitHub's code), while a sync that could not fetch stops the submission."""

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
