"""sync.sh on a stand-in cluster (conftest.py): it submits the Python publish as a CPU job on partition short (a login
node never runs our Python), working outside the clone, under the project's account, with its own log. The job first
commits each registered experiment's complete runs (core/scripts/push_results.py --commit: no fetch, rebase or push),
then runs CAA's sync, which commits CAA's runs and does the one rebase and the one push; run here end to end with a
laptop push meanwhile, so both results commits land on top of it and the clone is left clean."""

import json
import shlex
import subprocess

from .conftest import EXP, EXP_STAGE

CAA_SYNC = "python scripts/cluster/push_results.py --sync"
EXP_COMMIT = f"PYTHONPATH=core/src:{EXP}/src python core/scripts/push_results.py --experiment {EXP} --commit"


def test_sync_sh_submits_the_python_publish_as_a_cpu_job(cluster):
    dry = cluster.run("scripts/cluster/sync.sh", "--dry-run")
    assert dry.returncode == 0, dry.stdout + dry.stderr
    args = shlex.split(dry.stdout.strip())
    assert args[:4] == ["sbatch", "--partition=short", "--account=cs7980.202710", "--time=00:30:00"]
    assert not any(a.startswith("--gres") for a in args) and "--job-name=elm_sync" in args
    assert f"--chdir={cluster.jobs}" in args and f"--output={cluster.logs}/sync_%j.log" in args
    wrap = args[args.index("--wrap") + 1]
    # every registered experiment commits first, CAA's sync (the one rebase and push) comes last
    assert wrap == f'cd "{cluster.clone}" && source scripts/cluster/env.sh && {EXP_COMMIT} && {CAA_SYNC}'
    assert cluster.calls() == []
    p = cluster.run("scripts/cluster/sync.sh")
    assert p.returncode == 0, p.stdout + p.stderr
    (call,) = cluster.calls()
    assert call.startswith("sbatch --partition=short") and "Submitted batch job 4243" in p.stdout
    assert f"log: {cluster.logs}/sync_4243.log" in p.stdout
    aicr = shlex.split(cluster.run("scripts/cluster/sync.sh", "--platform", "aicr", "--dry-run").stdout.strip())
    # a clone without CAA's runs keeps data/INDEX.md as committed (platforms/aicr.sh ELM_CAA_INDEX=keep)
    assert aicr[aicr.index("--wrap") + 1].endswith(f"{CAA_SYNC} --keep-index") and "--partition=cpu" in aicr
    p = cluster.run("scripts/cluster/sync.sh", "--what")
    assert p.returncode == 2 and "unknown option" in p.stderr


def test_the_sync_job_commits_the_experiments_then_rebases_and_pushes_once(cluster):
    """A complete CAA run and a complete experiment run sit uncommitted in the clone (their jobs' publish failed) and
    the laptop pushed meanwhile. The sync job's command commits the experiment's run, then CAA's sync commits CAA's
    run and rebases both onto the laptop's commit and pushes: GitHub has all three, the experiment's commit holds only
    the experiment's files, and the clone has nothing left to commit."""
    for stage, path in (("scripts/fake/run.py", ""), (EXP_STAGE, f"core/src:{EXP}/src")):
        env = {k: v for k, v in cluster.env.items() if k not in ("ELM_COMMIT", "PYTHONPATH")}
        p = subprocess.run([str(cluster.store / "envs" / "elm" / "bin" / "python"), stage, "complete", "0"],
                           cwd=cluster.clone, env={**env, **({"PYTHONPATH": path} if path else {})},
                           capture_output=True, text=True, timeout=120)
        assert p.returncode == 0, p.stdout + p.stderr
    laptop = cluster.push_from_laptop("docs/notes.md", "laptop\n", pull=False)
    wrap = shlex.split(cluster.run("scripts/cluster/sync.sh", "--dry-run").stdout.strip())[-1]
    p = subprocess.run(["bash", "-c", wrap], env=cluster.env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    # exactly the two results commits on top of the laptop's, the experiment's first, then CAA's
    assert cluster.git("merge-base", "--is-ancestor", laptop, "origin/main") == ""
    on_top = cluster.git("log", "--format=%H %s", f"{laptop}..origin/main").splitlines()
    assert len(on_top) == 2
    (exp_commit,) = [ln.split()[0] for ln in on_top if "sample/2026-10-16_m_t-complete (commit, " in ln]
    (caa_commit,) = [ln.split()[0] for ln in on_top if "filter/2026-10-16_m_t-complete" in ln]
    assert cluster.git("merge-base", "--is-ancestor", exp_commit, caa_commit) == ""
    exp_files = cluster.git("show", "--name-only", "--format=", exp_commit).splitlines()
    assert exp_files and all(f.startswith(f"{EXP}/data/") for f in exp_files)      # the experiment's own paths only
    files = cluster.remote_files()
    assert f"{EXP}/data/runs/sample/2026-10-16_m_t-complete/run.json" in files
    assert "data/runs/filter/2026-10-16_m_t-complete/run.json" in files and "docs/notes.md" in files
    assert cluster.git("status", "--porcelain") == ""
    card = json.loads((cluster.clone / EXP / "data/runs/sample/2026-10-16_m_t-complete/run.json").read_text())
    assert card["status"] == "complete"
