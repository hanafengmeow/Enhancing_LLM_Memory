"""submit.sh on a stand-in cluster (conftest.py), what decides the sbatch options besides the flags: the platform
(--platform: scripts/cluster/platforms/<P>.sh, explorer by default; one without a file is refused), a job spec (--job:
the same commands as the same options on the command line, which win over the spec's values; anything but comments,
blank lines and JOB_<NAME>= assignments is refused), and an experiment's job (a script in a registered folder: its own
code commit, ELM_EXPERIMENT, core's backup). The other options: test_submit.py; the sync: test_submit_sync.py."""

import subprocess

from .conftest import EXP, EXP_STAGE
from .test_submit import STAGE, jobs

def spec(cluster, text: str, name: str = "e5.job") -> str:
    """A job spec ``text`` committed in the stand-in's clone at config/experiments/<name> (a place for the tests only:
    submit.sh takes a spec anywhere in the project); returns its path."""
    path = f"config/experiments/{name}"
    (cluster.clone / path).write_text(text, encoding="utf-8")
    cluster.git("add", "--", path)
    cluster.git("commit", "-q", "-m", f"spec {name}")
    return path


def test_platform_explorer_is_the_default_and_a_platform_without_a_file_is_refused(cluster):
    args = ["--dry-run", "--shards", "2", "--chain", "2", "--name", "e5", STAGE, "complete", "0"]
    default = cluster.run("scripts/cluster/submit.sh", *args)
    explorer = cluster.run("scripts/cluster/submit.sh", "--platform", "explorer", *args)
    assert default.returncode == 0 and explorer.stdout == default.stdout, explorer.stderr
    other = cluster.run("scripts/cluster/submit.sh", "--platform", "nowhere", *args)
    assert other.returncode == 2 and "no platform file scripts/cluster/platforms/nowhere.sh" in other.stderr
    assert other.stdout == "" and cluster.calls() == []


def accounts(cluster, balance: str) -> None:
    """A stand-in for Delta's `accounts` (its table: the account, its balance in whole hours, the hours deposited)."""
    path = cluster.root / "bin" / "accounts"
    path.write_text("#!/bin/sh\necho 'Account   Balance(Hours)   Deposited(Hours)  Project'\necho '-------'\n"
                    f"echo 'bjkt-delta-gpu   {balance}   12  generative ai'\necho 'bjkt-delta-cpu   50   50  x'\n",
                    encoding="utf-8")
    path.chmod(0o755)


def test_platform_aicr_packs_eight_b200_shards_into_one_full_node_job(cluster):
    """AICR (platforms/aicr.sh): a full B200 node (partition b200-fullnode, PriorityTier 11) runs 8 shards at once in one
    job, one card each (submit.sh --shards 8 --pack); its CPU jobs go to partition cpu; the account is the project's."""
    p = cluster.run("scripts/cluster/submit.sh", "--platform", "aicr", "--dry-run", "--gpu", "b200", "--partition",
                    "b200-fullnode", "--hours", "6", "--shards", "8", "--pack", "--name", "f72", STAGE, "complete", "0")
    assert p.returncode == 0, p.stderr
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("sbatch ")]
    assert lines[0].startswith("sbatch --partition=b200-fullnode --gres=gpu:b200:8 --time=6:00:00 ")
    assert "--account=p2026_0141_neu" in lines[0] and "--mem=384G" in lines[0] and "ELM_PACK=8" in lines[0]
    assert all(ln.startswith("sbatch --partition=cpu ") and "--account=p2026_0141_neu" in ln for ln in lines[1:])
    # 16 shards on two whole nodes: each submission one job of 8 cards running its 8 shards of the 16, no merge, no backup
    half = cluster.run("scripts/cluster/submit.sh", "--platform", "aicr", "--dry-run", "--gpu", "b200", "--partition",
                       "b200-fullnode", "--hours", "4", "--mem", "1100G", "--shards", "16", "--pack", "--only-shards",
                       "9,10,11,12,13,14,15,16", STAGE, "complete", "0")
    assert half.returncode == 0, half.stderr
    (one,) = [ln for ln in half.stdout.splitlines() if ln.startswith("sbatch ")]
    assert one.startswith("sbatch --partition=b200-fullnode --gres=gpu:b200:8 --time=4:00:00 --mem=1100G --cpus-per-task=32 ")
    assert ",ELM_PACK=8,ELM_PACK_SHARDS=9:10:11:12:13:14:15:16,ELM_PACK_OF=16 " in one.replace("\\,", ",")   # dry-run quotes ","
    assert one.endswith("complete 0")
    nine = cluster.run("scripts/cluster/submit.sh", "--platform", "aicr", "--dry-run", "--gpu", "b200", "--shards", "18",
                       "--pack", "--only-shards", "1,2,3,4,5,6,7,8,9", STAGE, "complete", "0")
    assert nine.returncode == 2 and "allows 8 GPU per job" in nine.stderr
    lone = cluster.run("scripts/cluster/submit.sh", "--platform", "aicr", "--dry-run", "--gpu", "b200", "--shards", "16",
                       "--pack", "--only-shards", "3", STAGE, "complete", "0")
    assert lone.returncode == 2 and "needs at least 2 shards" in lone.stderr
    h200 = cluster.run("scripts/cluster/submit.sh", "--platform", "aicr", "--dry-run", "--gpu", "h200", STAGE, "complete", "0")
    assert h200.returncode == 2 and "--gpu must be b200, rtx6000 or none on aicr, got h200" in h200.stderr
    long = cluster.run("scripts/cluster/submit.sh", "--platform", "aicr", "--dry-run", "--gpu", "b200", "--partition",
                       "b200-devel", "--hours", "5", STAGE, "complete", "0")
    assert long.returncode == 2 and "allows at most 4 hours" in long.stderr
    assert cluster.calls() == []


def test_platform_aicr_puts_an_rtx_pro_6000_job_on_its_own_partitions(cluster):
    """AICR's RTX PRO 6000 (platforms/aicr.sh, 2026-12-09): --gpu rtx6000 asks for gres gpu:rtx_pro_6000 on partition
    rtx-batch by default (never on the B200's b200-batch), takes rtx-devel's 4 hours when asked, is refused on a B200
    partition (and a B200 on an RTX one), and with --hq asks for one card and 95 GiB; the B200's default is unchanged."""
    def sbatch_lines(*options):
        p = cluster.run("scripts/cluster/submit.sh", "--platform", "aicr", "--dry-run", *options, STAGE, "complete", "0")
        assert p.returncode == 0, p.stderr
        return [ln for ln in p.stdout.splitlines() if ln.startswith("sbatch ")]
    rtx = sbatch_lines("--gpu", "rtx6000", "--hours", "24")
    assert rtx[0].startswith("sbatch --partition=rtx-batch --gres=gpu:rtx_pro_6000:1 --time=24:00:00 ")
    assert all(ln.startswith("sbatch --partition=cpu ") for ln in rtx[1:])
    devel = sbatch_lines("--gpu", "rtx6000", "--partition", "rtx-devel", "--hours", "4")
    assert devel[0].startswith("sbatch --partition=rtx-devel --gres=gpu:rtx_pro_6000:1 --time=4:00:00 ")
    assert sbatch_lines("--gpu", "b200")[0].startswith("sbatch --partition=b200-batch --gres=gpu:b200:1 --time=8:00:00 ")
    for card, partition in (("rtx6000", "b200-batch"), ("rtx6000", "b200-fullnode"), ("b200", "rtx-batch")):
        p = cluster.run("scripts/cluster/submit.sh", "--platform", "aicr", "--dry-run", "--gpu", card, "--partition",
                        partition, STAGE, "complete", "0")
        assert p.returncode == 2 and f"--partition {partition} holds no {card} cards on aicr" in p.stderr, (card, partition)
        assert p.stdout == ""
    long = cluster.run("scripts/cluster/submit.sh", "--platform", "aicr", "--dry-run", "--gpu", "rtx6000", "--partition",
                       "rtx-devel", "--hours", "5", STAGE, "complete", "0")
    assert long.returncode == 2 and "partition rtx-devel allows at most 4 hours" in long.stderr
    hq = cluster.run("scripts/cluster/submit.sh", "--hq", "--dry-run", "--platform", "aicr", "--gpu", "rtx6000", STAGE,
                     "complete", "0")
    assert hq.returncode == 0, hq.stdout + hq.stderr
    (line,) = [ln for ln in hq.stdout.splitlines() if " submit --name " in ln]
    assert "--resource gpus/nvidia=1 --resource vram=95 " in line and "--env ELM_GPU=rtx6000 " in line
    assert cluster.calls() == []


def test_platform_delta_asks_for_h200_by_gpus_per_node_and_puts_cpu_jobs_on_one_a40(cluster):
    """Delta (platforms/delta.sh): the H200 partition, a card asked for with --gpus-per-node and every job on nodes
    that mount /projects; its account takes GPU jobs only, so the merge and the backup ask for one A40."""
    accounts(cluster, "11")
    p = cluster.run("scripts/cluster/submit.sh", "--platform", "delta", "--dry-run", "--hours", "1", "--shards", "2",
                    "--name", "e5", STAGE, "complete", "0")
    assert p.returncode == 0, p.stderr
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("sbatch ")]
    gpu, cpu = lines[:2], lines[2:]
    assert len(gpu) == 2 and len(cpu) == 2                      # 2 shards; the merge and the backup
    for ln in gpu:
        assert ln.startswith("sbatch --partition=gpuH200x8 --gpus-per-node=1 --constraint=projects --time=1:00:00 ")
        assert "--account=bjkt-delta-gpu" in ln
    for ln in cpu:
        assert ln.startswith("sbatch --partition=gpuA40x4 --gpus-per-node=1 --constraint=projects ")
        assert "--account=bjkt-delta-gpu" in ln
    a100 = cluster.run("scripts/cluster/submit.sh", "--platform", "delta", "--dry-run", "--gpu", "a100", STAGE, "complete", "0")
    assert a100.returncode == 2 and "--gpu must be h200 or none on delta, got a100" in a100.stderr
    checks = cluster.run("scripts/cluster/submit.sh", "--platform", "delta", "--dry-run", "--hours", "1", "--checks-job", STAGE,
                    "complete", "0")
    assert checks.returncode == 0, checks.stderr
    tail = [ln for ln in checks.stdout.splitlines() if ln.startswith("sbatch ")][1:]   # the checks job and the backup
    assert len(tail) == 2 and all(ln.startswith("sbatch --partition=gpuA40x4 --gpus-per-node=1 --constraint=projects ")
                                  for ln in tail)
    none = cluster.run("scripts/cluster/submit.sh", "--platform", "delta", "--dry-run", "--gpu", "none", STAGE, "complete", "0")
    assert none.returncode == 0 and jobs(none.stdout)[0].startswith(
        "sbatch --partition=gpuA40x4 --gpus-per-node=1 --constraint=projects ")
    sync = cluster.run("scripts/cluster/sync.sh", "--platform", "delta", "--dry-run")
    assert sync.returncode == 0 and "--partition=gpuA40x4 --gpus-per-node=1 --constraint=projects " in sync.stdout
    assert cluster.calls() == []


def test_delta_refuses_hours_that_could_exceed_the_allocations_balance(cluster):
    """Every job of a submission at its time limit (the GPU tasks: hours x GPUs x tasks x the H200's 3.0; the CPU
    jobs on one A40: hours x 0.5) must fit the balance `accounts` prints; without a readable balance the submission is
    refused unless ELM_SKIP_BUDGET_CHECK=1 says to skip the check. sync.sh's CPU job is checked the same way."""
    run = ["scripts/cluster/submit.sh", "--platform", "delta", "--dry-run", "--hours", "2", "--chain", "2", STAGE, "complete", "0"]
    accounts(cluster, "13")                                      # 2 h x 2 tasks x 3.0 + the 2 h backup x 0.5 = 13.0
    assert cluster.run(*run).returncode == 0
    accounts(cluster, "12")
    over = cluster.run(*run)
    assert over.returncode == 2 and over.stdout == ""
    assert ("up to 13.0 of bjkt-delta-gpu's hours asked (2 h x 2 x 3.0 (h200) + 2 h x 1 x 0.5 (cpu)), above its "
            "balance of 12") in over.stderr
    accounts(cluster, "10")
    shards = cluster.run("scripts/cluster/submit.sh", "--platform", "delta", "--dry-run", "--hours", "1", "--shards", "3",
                         STAGE, "complete", "0")                 # 3 x 3.0 + (the 2 h merge + the 2 h backup) x 0.5 = 11.0
    assert shards.returncode == 2 and "up to 11.0 of" in shards.stderr
    accounts(cluster, "1")                                       # a CPU job alone: --gpu none's hours x 0.5
    cpu = cluster.run("scripts/cluster/submit.sh", "--platform", "delta", "--dry-run", "--gpu", "none", "--hours", "4",
                      STAGE, "complete", "0")
    assert cpu.returncode == 2 and "up to 2.0 of bjkt-delta-gpu's hours asked (4 h x 1 x 0.5 (cpu))" in cpu.stderr
    accounts(cluster, "0")
    sync = cluster.run("scripts/cluster/sync.sh", "--platform", "delta", "--dry-run")
    assert sync.returncode == 2 and "up to 0.5 of" in sync.stderr and "sbatch" not in sync.stdout
    accounts(cluster, "12")
    (cluster.root / "bin" / "accounts").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    unread = cluster.run(*run)
    assert unread.returncode == 2 and "cannot read bjkt-delta-gpu's balance" in unread.stderr
    skipped = cluster.run(*run, slurm={"ELM_SKIP_BUDGET_CHECK": "1"})
    assert skipped.returncode == 0 and "budget check skipped" in skipped.stderr
    explorer = cluster.run(*run[:1], "--dry-run", "--hours", "2", "--chain", "2", STAGE, "complete", "0")
    assert explorer.returncode == 0                              # Explorer has no budget: `accounts` is never asked
    assert cluster.calls() == []


def test_a_job_spec_submits_what_the_same_options_submit(cluster):
    """The spec names the script, its arguments and the resources; the sbatch commands are those of the same options
    on the command line, byte for byte (the comment and blank lines are skipped)."""
    path = spec(cluster, f"""# the H200 steering run's form: 4 shards, each a chain of 2 two-hour tasks
JOB_SCRIPT={STAGE}
JOB_ARGS=(complete 0 --tag "two words")

JOB_GPU=a100
JOB_HOURS=2
JOB_CHAIN=2
JOB_SHARDS=4
JOB_MEM=64G
JOB_NAME=steer-full2-knr-h200
""")
    flags = ["--gpu", "a100", "--hours", "2", "--chain", "2", "--shards", "4", "--mem", "64G", "--name", "steer-full2-knr-h200"]
    for where in ([], ["--partition", "gpu-short", "--run-date", "2026-10-19"]):
        by_spec = cluster.run("scripts/cluster/submit.sh", "--dry-run", *where, "--job", path)
        by_flags = cluster.run("scripts/cluster/submit.sh", "--dry-run", *where, *flags, STAGE, "complete", "0", "--tag", "two words")
        assert by_spec.returncode == 0, by_spec.stdout + by_spec.stderr
        assert by_spec.stdout == by_flags.stdout and len(jobs(by_spec.stdout)) == 5
    # an option on the command line wins over the spec's
    hours = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--hours", "1", "--shards", "2", "--job", path)
    assert hours.returncode == 0 and len(jobs(hours.stdout)) == 3 and "--time=1:00:00" in hours.stdout
    single = spec(cluster, f"JOB_SCRIPT={STAGE}\nJOB_ARGS=(complete 0)\n", "single.job")
    assert cluster.run("scripts/cluster/submit.sh", "--dry-run", "--job", single).stdout == \
        cluster.run("scripts/cluster/submit.sh", "--dry-run", STAGE, "complete", "0").stdout
    assert cluster.calls() == []


def test_job_spec_refusals(cluster):
    good = spec(cluster, f"JOB_SCRIPT={STAGE}\n", "good.job")
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--job", good, "complete", "0")
    assert p.returncode == 2 and "leave them off the command line" in p.stderr
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--job", "config/experiments/none.job")
    assert p.returncode == 2 and "no such job spec" in p.stderr
    code = spec(cluster, f"JOB_SCRIPT={STAGE}\nrm -rf data\n", "code.job")
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--job", code)
    assert p.returncode == 2 and "only comments, blank lines and JOB_<NAME>= assignments" in p.stderr and "2:rm -rf data" in p.stderr
    second = spec(cluster, f"JOB_SCRIPT={STAGE}; rm -rf data\nJOB_ARGS=($(cat /etc/passwd))\n", "second.job")
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--job", second)
    assert p.returncode == 2 and f"1:JOB_SCRIPT={STAGE}; rm -rf data" in p.stderr and "2:JOB_ARGS=($(cat" in p.stderr
    typo = spec(cluster, f"JOB_SCRIPT={STAGE}\nJOB_HOUR=2\n", "typo.job")
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--job", typo)
    assert p.returncode == 2 and "2:JOB_HOUR=2" in p.stderr
    for line in ("JOB_GPU=h200 touch made.txt", "JOB_ARGS=--exp x.yaml", "JOB_NAME=a>made.txt", "JOB_ARGS=(--exp a;touch made.txt)",
                 'JOB_NAME="a b"', "JOB_NAME=x\\\n# touch made.txt",                 # a backslash joins the next line
                 "JOB_ARGS=(')\n#'); touch made.txt", 'JOB_ARGS=(")\n#"); touch made.txt',   # a quote left open
                 "JOB_NAME='x\n#'; touch made.txt",                                 # ... outside the array too
                 'JOB_ARGS=(complete 0 --tag "$(touch made.txt)")',                  # a substitution in "..."
                 'JOB_ARGS=(complete 0 --tag "`touch made.txt`")'):
        bad = spec(cluster, f"JOB_SCRIPT={STAGE}\n{line}\n", "bad.job")
        p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--job", bad)
        assert p.returncode == 2 and f"2:{line.splitlines()[0]}" in p.stderr, (line, p.stderr)
        assert not (cluster.clone / "made.txt").exists()
    quoted = spec(cluster, f"JOB_SCRIPT={STAGE}\nJOB_ARGS=(complete 0 --tag 'a b' \"c;d\")\n", "quoted.job")
    assert cluster.run("scripts/cluster/submit.sh", "--dry-run", "--job", quoted).returncode == 0
    empty = spec(cluster, "JOB_GPU=h200\n", "empty.job")
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--job", empty)
    assert p.returncode == 2 and "sets no JOB_SCRIPT" in p.stderr
    assert cluster.calls() == []


def test_an_experiment_s_job_gets_its_own_code_commit_backup_and_name(cluster):
    """A script in a registered folder: the job is told its experiment (ELM_EXPERIMENT), its code commit is the last
    one of core/ and the folder (a later CAA commit does not move it, nor does a results commit under its data/), its
    default name drops <folder>/scripts/, and its backup is core's for that folder. A CAA job's commit is CAA's."""
    exp_commit = cluster.git("rev-parse", "HEAD")                     # the template's commit holds core/ and fake_exp/
    caa_commit = cluster.push_from_laptop("src/elm/later.py", '"""A later CAA module."""\n')
    (cluster.clone / EXP / "data" / "runs").mkdir(parents=True)
    (cluster.clone / EXP / "data" / "runs" / "note.txt").write_text("a result\n", encoding="utf-8")
    cluster.git("add", "-A")
    cluster.git("commit", "-q", "-m", "a results commit of the experiment")
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", EXP_STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    (job,) = jobs(p.stdout.replace("\\,", ","))                        # --dry-run prints the commas as \,
    assert f"ELM_COMMIT={exp_commit}," in job and f",ELM_EXPERIMENT={EXP},ELM_GPU=h200 " in job and "--job-name=sample_run " in job
    (backup,) = [ln for ln in p.stdout.splitlines() if "_backup_" in ln]
    assert backup.endswith(f"job.sh core/scripts/backup.py --experiment {EXP} --runs-file {cluster.logs}/runs_dry.txt")
    caa = cluster.run("scripts/cluster/submit.sh", "--dry-run", STAGE, "complete", "0")
    assert f"ELM_COMMIT={caa_commit}\\," in caa.stdout and "ELM_EXPERIMENT" not in caa.stdout
    assert "job.sh scripts/offsite/backup.py --runs-file" in caa.stdout
    shards = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--shards", "2", EXP_STAGE, "complete", "0")
    lines = jobs(shards.stdout)
    assert shards.returncode == 0 and len(lines) == 3                    # 2 shards and the merge
    assert all(f"\\,ELM_EXPERIMENT={EXP}" in ln for ln in lines)       # the merge too


def test_a_core_script_takes_its_experiment_from_its_argument_and_other_folders_must_be_registered(cluster):
    """core/scripts/<verb>.py acts on one experiment's data/: its --experiment names the job's experiment (so job.sh
    sets CORE_DATA_ROOT and imports shared_core from the snapshot), else it is refused; a script outside CAA's scripts/
    whose folder is not registered is refused rather than run as a CAA job."""
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--gpu", "none", "--hours", "1",
                    "core/scripts/backup.py", "--experiment", EXP, "--runs", "sample/x")
    assert p.returncode == 0, p.stdout + p.stderr
    (job,) = jobs(p.stdout.replace("\\,", ","))
    assert f",ELM_EXPERIMENT={EXP}," in job and "--job-name=backup " in job
    for script in (f"./{EXP_STAGE}", "./core/scripts/backup.py"):          # a leading ./ names the same script
        dotted = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--gpu", "none", "--hours", "1", script,
                             "--experiment", EXP)
        assert dotted.returncode == 0 and f"\\,ELM_EXPERIMENT={EXP}\\," in dotted.stdout, (script, dotted.stderr)
    for args, why in ((["core/scripts/backup.py", "--runs", "sample/x"], "give it --experiment <name>"),
                      (["core/scripts/backup.py", "--experiment", "other"], "other is not an experiment folder"),
                      (["core/scripts/fetch.py", "--experiment=other"], "other is not an experiment folder")):
        p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "--gpu", "none", "--hours", "1", *args)
        assert p.returncode == 2 and why in p.stderr and p.stdout == "", (args, p.stderr)
    (cluster.clone / "other" / "scripts").mkdir(parents=True)
    (cluster.clone / "other" / "scripts" / "run.py").write_text("print(1)\n", encoding="utf-8")
    p = cluster.run("scripts/cluster/submit.sh", "--dry-run", "other/scripts/run.py")
    assert p.returncode == 2 and "other is not an experiment folder of experiments.txt" in p.stderr
    assert cluster.calls() == []


def test_a_stray_experiment_variable_of_the_login_shell_never_reaches_a_job(cluster):
    """--export=ALL hands the login shell's variables to every job: an ELM_EXPERIMENT, CORE_DATA_ROOT or CORE_EXPERIMENT
    left there would make a CAA job publish with core's push; submit.sh drops them, and an experiment's job gets only
    its own ELM_EXPERIMENT (env.sh drops the CORE_* ones too; job.sh sets CORE_DATA_ROOT itself)."""
    stray = {"ELM_EXPERIMENT": EXP, "CORE_DATA_ROOT": "/elsewhere", "CORE_EXPERIMENT": EXP}
    for script, want in ((STAGE, "ELM_EXPERIMENT= CORE_DATA_ROOT= CORE_EXPERIMENT="),
                         (EXP_STAGE, "ELM_EXPERIMENT= CORE_DATA_ROOT= CORE_EXPERIMENT=")):
        (cluster.root / "calls.txt.env").unlink(missing_ok=True)
        p = subprocess.run(["bash", str(cluster.clone / "scripts/cluster/submit.sh"), "--no-sync", "--no-backup", script,
                            "complete", "0"], cwd=cluster.clone, env={**cluster.env, **stray}, capture_output=True,
                           text=True, timeout=120)
        assert p.returncode == 0, p.stdout + p.stderr
        assert (cluster.root / "calls.txt.env").read_text(encoding="utf-8").splitlines() == [want]
    exp_job = [c for c in cluster.calls() if EXP_STAGE in c][-1]
    assert f",ELM_EXPERIMENT={EXP}," in exp_job                           # the experiment's own, through --export
