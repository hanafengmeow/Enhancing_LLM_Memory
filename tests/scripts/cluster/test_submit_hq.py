"""submit.sh --hq on a stand-in cluster (conftest.py): the job goes on HyperQueue's task list instead of to sbatch. The
hq command carries the task's priority, the time a worker must have left, the crash limit, one card and the card's
memory (--gpu a100: 80 GiB, which an H200's worker has too; --gpu h200: 141), and hands job.sh the variables an sbatch
job gets plus the task's key (unique per submission) and, unless --no-backup, the backup at the task's end, and runs
the task's own copy of job.sh, taken at submission. What belongs to sbatch (hours, a
chain, a partition, shards, a checks job, --after, a CPU job) is refused, never dropped; a job spec's hours and chain
are left unused and said so; a platform without HyperQueue (Delta) refuses --hq. The task itself: test_job_hq.py."""

import re

from .conftest import EXP, EXP_STAGE, executable
from .test_submit import STAGE
from .test_submit_spec import spec

SUBMIT = "scripts/cluster/submit.sh"


def hq_line(out: str) -> str:
    (line,) = [ln for ln in out.splitlines() if " submit --name " in ln]
    return line


def test_hq_builds_one_task_with_its_priority_time_card_and_the_job_s_variables(cluster):
    p = cluster.run(SUBMIT, "--hq", "--dry-run", "--priority", "7", "--min-minutes", "45", "--crash-limit", "3",
                    "--name", "e5", "--run-date", "2026-11-12", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    line = hq_line(p.stdout)
    assert line.startswith(f"{cluster.env['HOME']}/bin/hq-v0.27.0/hq submit --name e5 --priority 7 --time-request 45m --crash-limit 3 ")
    assert "--resource gpus/nvidia=1 --resource vram=141 " in line                    # the default card: the H200 only
    key = re.search(r"ELM_JOB_KEY=(hq_\d{8}-\d{6}_e5_\d+) ", line).group(1)        # date, time, name, process id
    assert f"--cwd {cluster.jobs} --stdout {cluster.logs}/e5_{key}_%\\{{INSTANCE_ID\\}}.log --stderr none " in line
    sub = cluster.submitted()
    for pair in (f"ELM_PROJECT={cluster.clone}", f"ELM_JOBS={cluster.jobs}", "ELM_RUN_DATE=2026-11-12",
                 f"ELM_COMMIT={sub['ELM_COMMIT']}", f"ELM_HEAD={sub['ELM_HEAD']}", "ELM_GPU=h200",
                 "ELM_PLATFORM=explorer", f"ELM_JOB_KEY={key}", "ELM_BACKUP=1"):
        assert f"--env {pair} " in line, pair
    assert "ELM_EXPERIMENT" not in line                                              # one of CAA's scripts
    assert line.endswith(f"-- bash {cluster.logs}/job_{key}.sh {STAGE} complete 0")     # its own copy of job.sh
    assert not (cluster.logs / f"job_{key}.sh").exists()                              # --dry-run copies nothing
    assert "sbatch" not in p.stdout and cluster.calls() == []                         # no job of sbatch's, no backup job


def test_hq_defaults_the_a100_s_memory_no_backup_and_an_experiment_s_task(cluster):
    p = cluster.run(SUBMIT, "--hq", "--dry-run", "--gpu", "a100", "--no-backup", EXP_STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    line = hq_line(p.stdout)
    assert "--priority 0 --time-request 20m --crash-limit 10 " in line
    assert "--resource vram=80 " in line and "--env ELM_GPU=a100 " in line            # an H200's worker has 80 too
    assert f"--env ELM_EXPERIMENT={EXP} " in line and "ELM_BACKUP" not in line
    assert re.search(rf"-- bash {re.escape(str(cluster.logs))}/job_hq_\S+\.sh {re.escape(EXP_STAGE)} complete 0$", line)


def test_hq_refuses_what_belongs_to_sbatch(cluster):
    for option in (["--hours", "2"], ["--chain", "2"], ["--partition", "gpu-short"], ["--shards", "2"],
                   ["--shards", "2", "--pack"], ["--checks-job"], ["--after", "1"], ["--mail"],
                   ["--shards", "2", "--only-shards", "1"]):
        p = cluster.run(SUBMIT, "--hq", "--dry-run", *option, STAGE, "complete", "0")
        assert p.returncode == 2 and "does not go with --hq" in p.stderr and p.stdout == "", option
        assert option[0] in p.stderr
    cpu = cluster.run(SUBMIT, "--hq", "--dry-run", "--gpu", "none", STAGE, "complete", "0")
    assert cpu.returncode == 2 and "--gpu none does not go with --hq" in cpu.stderr and cpu.stdout == ""
    mem = cluster.run(SUBMIT, "--hq", "--dry-run", "--mem", "64G", STAGE, "complete", "0")
    assert mem.returncode == 2 and "--mem does not go with --hq" in mem.stderr
    card = cluster.run(SUBMIT, "--hq", "--dry-run", "--gpu", "v100", STAGE, "complete", "0")
    assert card.returncode == 2 and card.stdout == ""
    for name, value in (("--priority", "high"), ("--min-minutes", "0"), ("--min-minutes", "1.5"), ("--crash-limit", "0")):
        p = cluster.run(SUBMIT, "--hq", "--dry-run", name, value, STAGE, "complete", "0")
        assert p.returncode == 2 and name in p.stderr and p.stdout == "", (name, value)
    for name in ("--priority", "--min-minutes", "--crash-limit"):                     # hq's options without --hq
        p = cluster.run(SUBMIT, "--dry-run", name, "5", STAGE, "complete", "0")
        assert p.returncode == 2 and "go with --hq" in p.stderr and p.stdout == ""
    assert cluster.calls() == []


def test_hq_is_refused_on_a_platform_without_it(cluster):
    p = cluster.run(SUBMIT, "--hq", "--dry-run", "--platform", "delta", STAGE, "complete", "0")
    assert p.returncode == 2 and "no HyperQueue on platform delta" in p.stderr and p.stdout == ""


def test_hq_on_aicr_asks_for_one_b200_and_its_memory(cluster):
    """AICR (2026-12-09): one card and 179 GiB, which every B200 worker declares per card (platforms/aicr.sh)."""
    p = cluster.run(SUBMIT, "--hq", "--dry-run", "--platform", "aicr", "--gpu", "b200", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    line = hq_line(p.stdout)
    assert "--resource gpus/nvidia=1 --resource vram=179 " in line
    assert "--env ELM_GPU=b200 " in line and "--env ELM_PLATFORM=aicr " in line
    h200 = cluster.run(SUBMIT, "--hq", "--dry-run", "--platform", "aicr", "--gpu", "h200", STAGE, "complete", "0")
    assert h200.returncode == 2 and h200.stdout == ""


def test_hq_on_aicr_runs_an_rtx_pro_6000_task_in_pool_rtx_only(cluster):
    """AICR (2026-12-09; platforms/aicr.sh): the RTX PRO 6000 workers form pool rtx and declare no vram, so Qwen3-32B
    work queued there never takes a B200 worker (kept for Qwen2.5-72B): a task of --gpu rtx6000 --pool rtx asks for
    poolrtx=1 and no vram; --pool rtx with --gpu b200 is refused, and so is --gpu rtx6000 without the pool (it would
    ask for vram, which only the B200 workers declare)."""
    p = cluster.run(SUBMIT, "--hq", "--dry-run", "--platform", "aicr", "--gpu", "rtx6000", "--pool", "rtx", STAGE,
                    "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    line = hq_line(p.stdout)
    assert "--resource gpus/nvidia=1 --resource poolrtx=1 --cwd " in line and "vram" not in line
    assert "--env ELM_GPU=rtx6000 " in line and "--env ELM_PLATFORM=aicr " in line
    b200 = cluster.run(SUBMIT, "--hq", "--dry-run", "--platform", "aicr", "--gpu", "b200", "--pool", "rtx", STAGE,
                       "complete", "0")
    assert b200.returncode == 2 and "--pool rtx holds rtx6000 cards, and the job asks for --gpu b200" in b200.stderr
    bare = cluster.run(SUBMIT, "--hq", "--dry-run", "--platform", "aicr", "--gpu", "rtx6000", STAGE, "complete", "0")
    assert bare.returncode == 2 and "no HyperQueue workers on card rtx6000 on aicr (elm_hq_vram); --pool rtx holds it" in bare.stderr
    plain = hq_line(cluster.run(SUBMIT, "--hq", "--dry-run", "--platform", "aicr", "--gpu", "b200", STAGE, "complete", "0").stdout)
    assert "--resource vram=179 " in plain and "--resource pool" not in plain
    for q in (b200, bare):
        assert q.stdout == ""
    assert cluster.calls() == []


def test_hq_leaves_a_spec_s_hours_and_chain_unused_and_refuses_its_shards(cluster):
    path = spec(cluster, f"JOB_SCRIPT={STAGE}\nJOB_ARGS=(complete 0)\nJOB_GPU=a100\nJOB_HOURS=2\nJOB_CHAIN=3\nJOB_NAME=t07\n")
    p = cluster.run(SUBMIT, "--hq", "--dry-run", "--priority", "2", "--job", path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "leaves the spec's JOB_HOURS=2 and JOB_CHAIN=3 unused" in p.stdout
    line = hq_line(p.stdout)
    assert " submit --name t07 --priority 2 " in line and "--resource vram=80 " in line
    assert line.endswith(f".sh {STAGE} complete 0") and "/job_hq_" in line and "--array" not in line
    shards = spec(cluster, f"JOB_SCRIPT={STAGE}\nJOB_ARGS=(complete 0)\nJOB_SHARDS=4\n", "shards.job")
    p = cluster.run(SUBMIT, "--hq", "--dry-run", "--job", shards)
    assert p.returncode == 2 and "JOB_SHARDS, JOB_PACK or JOB_CHECKS" in p.stderr and "submit --name" not in p.stdout


def test_hq_submits_the_task_and_a_failed_hq_puts_nothing_on_the_list(cluster):
    hq = executable(cluster.root / "bin" / "hq", '#!/bin/sh\necho "hq $*" >> "$STUB_LOG"\necho "Job submitted successfully, job ID: 7"\n')
    cluster.env["ELM_HQ"] = str(hq)
    p = cluster.run(SUBMIT, "--hq", "--no-sync", "--name", "e5", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    (call,) = cluster.calls()                                                         # one hq call, no sbatch at all
    key = re.search(r"ELM_JOB_KEY=(\S+)", call).group(1)
    assert call.startswith("hq submit --name e5 --priority 0 ") and call.endswith(f"{cluster.logs}/job_{key}.sh {STAGE} complete 0")
    copy = cluster.logs / f"job_{key}.sh"                                             # the file the task runs at every start
    assert copy.read_text(encoding="utf-8") == (cluster.clone / "scripts" / "cluster" / "job.sh").read_text(encoding="utf-8")
    assert "Job submitted successfully, job ID: 7" in p.stdout
    assert f"snapshot of {cluster.submitted()['ELM_HEAD'][:7]} in {cluster.jobs}/{key}" in p.stdout
    assert "gpu: h200 (a worker with at least 141 GiB) | priority: 0 | needs 20 min left" in p.stdout
    assert f"log: {cluster.logs}/e5_{key}_<start>.log | backup: at the end of the task" in p.stdout
    executable(hq, '#!/bin/sh\necho "hq: error: the server is not running" >&2\nexit 1\n')
    p = cluster.run(SUBMIT, "--hq", "--no-sync", "--name", "refused", STAGE, "complete", "0")
    assert p.returncode == 1 and "hq submit failed" in p.stderr and "nothing was put on the list" in p.stderr
    assert not list(cluster.logs.glob("job_hq_*_refused_*.sh"))                       # no copy left of a task that is not listed


def test_two_hq_tasks_of_one_name_get_two_keys_and_an_argument_with_a_space_stays_one(cluster):
    hq = executable(cluster.root / "bin" / "hq", '#!/bin/sh\nfor a in "$@"; do echo "arg:$a" >> "$STUB_LOG"; done\n'
                                                 'echo "Job submitted successfully, job ID: 7"\n')
    cluster.env["ELM_HQ"] = str(hq)
    # the clock stands still for the key's date and time: both submissions happen in the same second
    executable(cluster.root / "bin" / "date", '#!/bin/sh\ncase "$1" in +%Y%m%d-%H%M%S) echo 20261112-050000 ;; *) exec /bin/date "$@" ;; esac\n')
    for _ in range(2):
        p = cluster.run(SUBMIT, "--hq", "--no-sync", "--name", "e5", STAGE, "two words", "0")
        assert p.returncode == 0, p.stdout + p.stderr
    keys = [c.split("=", 1)[1] for c in cluster.calls() if c.startswith("arg:ELM_JOB_KEY=")]
    assert len(keys) == 2 and keys[0] != keys[1] and all(k.startswith("hq_20261112-050000_e5_") for k in keys)
    assert cluster.calls().count("arg:two words") == 2 and "arg:two" not in cluster.calls()
    dry = cluster.run(SUBMIT, "--hq", "--dry-run", STAGE, "two words", "0")
    assert dry.stdout.rstrip().endswith(f"{STAGE} two\\ words 0")


def test_a_pool_task_asks_for_its_pool_and_no_card_memory(cluster):
    """--pool ta (2026-11-13): the cards of the queue under the other Slurm account are kept for one line of work. A
    pool task asks for the pool's resource and for no vram, so only that pool's workers (which declare no vram) take
    it; a task without --pool asks for vram, which those workers lack, so it never runs there."""
    p = cluster.run(SUBMIT, "--hq", "--dry-run", "--pool", "ta", "--priority", "200", "--name", "bipo", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    line = hq_line(p.stdout)
    assert "--resource gpus/nvidia=1 --resource poolta=1 --cwd " in line and "vram" not in line
    assert " submit --name bipo --priority 200 " in line and "--env ELM_GPU=h200 " in line
    plain = hq_line(cluster.run(SUBMIT, "--hq", "--dry-run", STAGE, "complete", "0").stdout)
    assert "--resource vram=141 " in plain and "--resource pool" not in plain


def test_pool_refusals(cluster):
    unknown = cluster.run(SUBMIT, "--hq", "--dry-run", "--pool", "tb", STAGE, "complete", "0")
    assert unknown.returncode == 2 and "must be one of the platform's HyperQueue pools (ta), got tb" in unknown.stderr
    card = cluster.run(SUBMIT, "--hq", "--dry-run", "--pool", "ta", "--gpu", "a100", STAGE, "complete", "0")
    assert card.returncode == 2 and "--pool ta holds h200 cards" in card.stderr
    sbatch = cluster.run(SUBMIT, "--dry-run", "--pool", "ta", STAGE, "complete", "0")           # --pool without --hq
    assert sbatch.returncode == 2 and "go with --hq" in sbatch.stderr
    for p in (unknown, card, sbatch):
        assert p.stdout == ""
    for name in ("t_a", "t-a", "ta_"):        # hq v0.27.0 refuses "_" and "-" in a resource name (AICR, 2026-12-09): no
        bad = cluster.run(SUBMIT, "--hq", "--dry-run", "--pool", name, STAGE, "complete", "0")   # platform lists one
        assert bad.returncode == 2 and f"HyperQueue pools (ta), got {name}" in bad.stderr, name   # (test_env.py)
        assert bad.stdout == ""
    for hq in (["--hq"], []):                 # an empty --pool is refused, never read as no pool
        empty = cluster.run(SUBMIT, *hq, "--dry-run", "--pool", "", STAGE, "complete", "0")
        assert empty.returncode == 2 and "--pool needs a pool's name, got an empty value" in empty.stderr, hq
        assert empty.stdout == ""
    assert cluster.calls() == []


def test_a_pool_task_s_summary_names_its_pool(cluster):
    hq = executable(cluster.root / "bin" / "hq", '#!/bin/sh\necho "hq $*" >> "$STUB_LOG"\necho "Job submitted successfully, job ID: 9"\n')
    cluster.env["ELM_HQ"] = str(hq)
    p = cluster.run(SUBMIT, "--hq", "--no-sync", "--pool", "ta", "--name", "bipo", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "gpu: h200 (pool ta only) | priority: 0" in p.stdout
    (call,) = cluster.calls()
    assert "--resource poolta=1 " in call and "vram" not in call


def test_hq_gpus_asks_for_n_cards_and_n_times_their_memory(cluster):
    """--gpus N (2026-12-16): Llama 3.3 70B in bf16 (about 141 GB) needs two H200 in one task; the model code spreads
    over every card it sees. The task asks for 2 cards and 2 x 141 GiB, which only a worker started on two cards has;
    the default stays exactly one card and one card's memory."""
    p = cluster.run(SUBMIT, "--hq", "--dry-run", "--gpus", "2", "--gpu", "h200", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "--resource gpus/nvidia=2 --resource vram=282 --cwd " in hq_line(p.stdout)
    a100 = hq_line(cluster.run(SUBMIT, "--hq", "--dry-run", "--gpus", "3", "--gpu", "a100", STAGE, "complete", "0").stdout)
    assert "--resource gpus/nvidia=3 --resource vram=240 --cwd " in a100
    plain = hq_line(cluster.run(SUBMIT, "--hq", "--dry-run", STAGE, "complete", "0").stdout)
    assert "--resource gpus/nvidia=1 --resource vram=141 --cwd " in plain
    one = hq_line(cluster.run(SUBMIT, "--hq", "--dry-run", "--gpus", "1", STAGE, "complete", "0").stdout)
    def keyless(line: str) -> str:                       # the task's key (date, time, process id) differs per submission
        return line.replace(re.search(r"ELM_JOB_KEY=(\S+)", line).group(1), "KEY")
    assert keyless(one) == keyless(plain)                                            # --gpus 1 is the default


def test_hq_gpus_with_a_pool_keeps_the_pool_and_asks_for_n_cards(cluster):
    p = cluster.run(SUBMIT, "--hq", "--dry-run", "--gpus", "2", "--pool", "ta", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    line = hq_line(p.stdout)
    assert "--resource gpus/nvidia=2 --resource poolta=1 --cwd " in line and "vram" not in line


def test_hq_gpus_summary_names_the_cards(cluster):
    hq = executable(cluster.root / "bin" / "hq", '#!/bin/sh\necho "hq $*" >> "$STUB_LOG"\necho "Job submitted successfully, job ID: 8"\n')
    cluster.env["ELM_HQ"] = str(hq)
    p = cluster.run(SUBMIT, "--hq", "--no-sync", "--gpus", "2", "--name", "llama70", STAGE, "complete", "0")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "gpu: h200 x 2 (a worker with at least 282 GiB) | priority: 0" in p.stdout
    (call,) = cluster.calls()
    assert "--resource gpus/nvidia=2 --resource vram=282 " in call


def test_hq_gpus_refusals(cluster):
    sbatch = cluster.run(SUBMIT, "--dry-run", "--gpus", "2", STAGE, "complete", "0")              # --gpus without --hq
    assert sbatch.returncode == 2 and "--gpus goes with --hq" in sbatch.stderr and sbatch.stdout == ""
    for value in ("0", "x", "-1", "1.5", "", "02"):   # "02": bash would read 08 as octal
        p = cluster.run(SUBMIT, "--hq", "--dry-run", "--gpus", value, STAGE, "complete", "0")
        assert p.returncode == 2 and f"--gpus needs a whole number of cards >= 1, got {value}" in p.stderr, value
        assert p.stdout == ""
    assert cluster.calls() == []
