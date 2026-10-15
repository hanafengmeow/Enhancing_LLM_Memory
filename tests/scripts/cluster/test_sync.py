"""sync.sh on a stand-in cluster (conftest.py): it submits push_results.py --sync as a CPU job on partition short
(a login node never runs our Python), working outside the clone, under the project's account, with its own log."""

import shlex


def test_sync_sh_submits_the_python_publish_as_a_cpu_job(cluster):
    dry = cluster.run("scripts/cluster/sync.sh", "--dry-run")
    assert dry.returncode == 0, dry.stdout + dry.stderr
    args = shlex.split(dry.stdout.strip())
    assert args[:4] == ["sbatch", "--partition=short", "--account=cs7980.202710", "--time=00:30:00"]
    assert not any(a.startswith("--gres") for a in args) and "--job-name=elm_sync" in args
    assert f"--chdir={cluster.jobs}" in args and f"--output={cluster.logs}/sync_%j.log" in args
    wrap = args[args.index("--wrap") + 1]
    assert wrap.endswith("source scripts/cluster/env.sh && python scripts/cluster/push_results.py --sync")
    assert wrap.startswith(f'cd "{cluster.clone}"') and cluster.calls() == []
    p = cluster.run("scripts/cluster/sync.sh")
    assert p.returncode == 0, p.stdout + p.stderr
    (call,) = cluster.calls()
    assert call.startswith("sbatch --partition=short") and "Submitted batch job 4243" in p.stdout
    assert f"log: {cluster.logs}/sync_4243.log" in p.stdout
    p = cluster.run("scripts/cluster/sync.sh", "--what")
    assert p.returncode == 2 and "unknown option" in p.stderr
