# Running the GPU stages on the Explorer cluster

A how-to, one block at a time. The rules (what is allowed where, the account) are in
[.claude/rules/cluster.md](../.claude/rules/cluster.md); the step-by-step procedure Claude follows is the
cluster skill ([.claude/skills/cluster/SKILL.md](../.claude/skills/cluster/SKILL.md)).

Why the cluster: its H200 GPU has 143 GB of memory, so even Qwen3-32B fits without quantisation
(Colab's A100 with 40 GB only fits 8B and 14B).

## Where things live (decided 2026-10-14)

| What | Where | Who can open it | Deleted when |
|---|---|---|---|
| The git clone of this repository: code, `data/`, every run folder the jobs write | `~/Enhancing_LLM_Memory` (`/home/feng.yi3`) | only you | never (home is not purged) |
| The deploy key that lets the clone push to GitHub | `~/.ssh/elm_deploy` | only you | never |
| Job logs, and each job's list of the runs it wrote (`runs_<jobid>.txt`) | `~/elm_logs` | only you | never |
| Each job's code snapshot: a git worktree of the clone at the commit the job was submitted from, without `data/` (a few MB) | `~/elm_jobs/<job id>` (a chain: its array id) | only you | by `job.sh` when the job or chain ends well; kept after a failure until you remove it (section f) |
| The Python environment `envs/elm`, the model cache `hf_cache`, conda's package cache `conda_pkgs` | `/courses/CS7980.202710/students/feng.yi3` (the course folder) | you, the course staff, RC staff | when the course closes (after the final grades) |
| Nothing | `/scratch/feng.yi3` | only you | the first Tuesday of every month |

Sizes measured on 2026-10-14: Qwen3-32B 65.5 GB, the environment 7.1 GB, the home folder 0.8 GB before
the clone. The home folder holds at most 75 GB (RC documentation; `check-quota` did not answer that day),
so the model goes to the course folder. The Qwen3-0.6B model is no longer kept: smoke tests use Qwen3-32B
(user, 2026-10-14). No key or password ever goes to the cluster: `.env` stays on the laptop (it is not in
git), and the course folder holds nothing secret. One exception (user, 2026-10-20): the Hugging Face token that can
write the data backup only, in `~/.config/elm/hf_token` (docs/offsite_data.md).

## What we know

- Login host `login.explorer.northeastern.edu`, user `feng.yi3`; web terminal: Open OnDemand shell
  (<https://ood.explorer.northeastern.edu/pun/sys/shell/ssh/default>).
- Partition `gpu`: batch jobs up to 8 hours, `--gres=gpu:h200:1`. Partition `gpu-interactive`: at
  most 2 hours and 1 GPU, for short checks only. `courses-gpu` is mostly P100 with 16 GB: too old.
- 2026-10-02: an H200 (143,771 MiB, CUDA 12.8) was granted within seconds on `gpu-interactive`.
- 2026-10-08: the environment works on an H200 and python exits normally in a batch job.
- Every job is charged to the account `cs7980.202710` (`ELM_ACCOUNT` in `scripts/cluster/env.sh`).
- 2026-10-14: GitHub is reachable from the login node and from a CPU compute node of partition `short`
  (SSH port 22 directly; HTTPS through the proxy 10.99.0.130:3128). A GPU node is not tested yet: every
  job's log ends with "GitHub: reachable" or "GitHub: NOT reachable" (a read-only `git ls-remote origin`),
  also a job that wrote no run.

| File in scripts/cluster/ | What it does |
|---|---|
| `env.sh` | Enter the environment: `source scripts/cluster/env.sh` (every job and every shell starts with it); defines the places above, sources the platform file, and reads `experiments.txt` (the one registry of experiment folders) into the code-path lists. |
| `platforms/explorer.sh` | What is particular to Explorer: the account, the course folder, the partitions and their hours, the per-user limits, how to ask for an H200 or the 80 GB A100. `submit.sh --platform P` picks `platforms/P.sh` (default explorer, the only one written; NCSA Delta's waits for its trial: job arrays, afterok, a partition for the CPU jobs). |
| `setup_env.sh` | Batch job: build the environment with the exact versions of `elm.lock.txt`, install this project, `core/` (shared_core) and every registered experiment folder into it (editable), check that every package has all its files, `pip check` and the versions. |
| `elm.lock.txt` | The environment's exact package versions (copied from the 2026-10-08 environment). |
| `download_models.sh` | Batch job: download model weights into the course folder's `hf_cache` (default Qwen/Qwen3-32B). |
| `check_gpu.py` | Short check of the environment, the GPU and the model cache (default `qwen3-32b`). |
| `bench_model.py` | The speed test (plan v3; the full design runs none, docs/experiment_design.md step 5: the first job's log gives the real speed): seconds per letter question, open answer and candidate scoring, batched = unbatched check, on 50 real papers. |
| `submit.sh` | Bring the clone up to date with plain git (section d), then submit a GPU job (or a chain of them) that runs one of our scripts, on an H200 or an 80 GB A100 (`--gpu`). |
| `sync.sh` | Submit the Python publish as a CPU job on partition short (section e): each registered experiment's `core/scripts/push_results.py --experiment <name> --commit`, then `push_results.py --sync`; the Python publish never runs on a login node. |
| `job.sh` | The body of every job that `submit.sh` submits (not called by hand): makes (or, in a chain, reuses) the job's code snapshot, checks the code and where python imports it from, runs, cancels a chain's waiting tasks when that is decided (section d), commits and pushes the results, checks that GitHub is reachable, removes the snapshot when the job ended well. |
| `push_results.py` | Commit and push run results (`--job` at the end of a job, `--sync` on the laptop or in the CPU job of `sync.sh`, never on a login node; `--unfinished` lists a job's runs that are not complete, for job.sh). |

## a. Once: the deploy key and the clone

On a login node. The key gives write access to this one repository only, and can be removed on GitHub at
any time.

```bash
ssh-keygen -t ed25519 -N "" -C "Explorer deploy key, Enhancing_LLM_Memory" -f ~/.ssh/elm_deploy
cat ~/.ssh/elm_deploy.pub
```

The user adds the printed line on GitHub: the repository's Settings, Deploy keys, Add deploy key, with
"Allow write access" ticked. Then GitHub's host key is checked and the repository is cloned:

```bash
ssh-keyscan -t ed25519 github.com > ~/gh_host_key && ssh-keygen -lf ~/gh_host_key
cat ~/gh_host_key >> ~/.ssh/known_hosts && rm ~/gh_host_key
SSH="ssh -i ~/.ssh/elm_deploy -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"
GIT_SSH_COMMAND="$SSH" git clone git@github.com:hanafengmeow/Enhancing_LLM_Memory.git ~/Enhancing_LLM_Memory
cd ~/Enhancing_LLM_Memory
git config core.sshCommand "$SSH"
git config user.name "Hana Feng"
git config user.email "yifeng.hana@gmail.com"
mkdir -p ~/elm_logs
```

The fingerprint printed by `ssh-keygen -lf` must be the one GitHub publishes for ed25519
(`SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU`,
<https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints>).
The identity is set in this clone only, so every commit the cluster makes is the user's. The SSH options
make a push fail within about a minute instead of hanging when GitHub cannot be reached (`BatchMode`: never
ask for a password).

AICR's clone `~/Enhancing_LLM_Memory` is set up the same way since 2026-12-09: origin
`git@github.com:hanafengmeow/Enhancing_LLM_Memory.git`, its own deploy key `~/.ssh/elm_deploy` (on GitHub as "AICR",
read-write) through `core.sshCommand`. Before, origin was a bare relay repository `~/elm_origin.git` on AICR that the
laptop pushed to; it is no longer used (kept, not deleted). AICR's job code snapshots live in
`$ELM_STORE/elm_jobs` = `/work/neu/p2026_0141_neu/$USER/elm_jobs` (platforms/aicr.sh `ELM_JOBS`), not `~/elm_jobs`: AICR's /home allows
500,000 files, a snapshot holds about 2,000, and 249 of them filled it on 2026-12-09.

## b. The environment and the model (once; again only if the course folder is lost)

On a login node, from the clone:

```bash
cd ~/Enhancing_LLM_Memory
sbatch scripts/cluster/setup_env.sh
```

The model: until the scratch purge of 2026-11-03 the old copy on scratch can be copied (no download);
afterwards, or if the copy fails, it is downloaded (65.5 GB). `-L` matters: in the scratch cache every file of
the model is a link into `hub/blobs/`, so a copy without it copies only the links (2026-10-14: 0 GB copied). Copy only
`refs/` and `snapshots/` (with `-L` the snapshot files become the real files): copying the model's `blobs/` folder
as well stores everything twice (2026-10-14: 124 GB instead of 62 GB):

```bash
sbatch -p short -A cs7980.202710 -t 02:00:00 -c 2 --mem=4G -J elm_copy -o /home/%u/elm_logs/copy_%j.log \
  --wrap 'M=models--Qwen--Qwen3-32B; D=/courses/CS7980.202710/students/$USER/hf_cache/hub/$M; mkdir -p $D && rsync -a /scratch/$USER/hf_cache/hub/$M/refs $D/ && rsync -aL /scratch/$USER/hf_cache/hub/$M/snapshots $D/ && echo done'
sbatch scripts/cluster/download_models.sh                       # instead of the copy: Qwen/Qwen3-32B
sbatch scripts/cluster/download_models.sh Qwen/Qwen3-8B         # another model
```

The environment's log (`~/elm_logs/env_<jobid>.log`) must end with "the installed versions are those of
.../elm.lock.txt" and "done". The job is safe to run again after a time limit: it creates an environment
again whose python has no pip (a conda create cut off), and installs again every package that misses a
file of its RECORD (a pip install cut off). It stops with "ERROR" and exit status 1 when files are still
missing, when `pip check` finds a requirement that is not met, or when the versions differ from the lock
file. The model is complete when its files add up to 65.5 GB:

```bash
ls -lL /courses/CS7980.202710/students/$USER/hf_cache/hub/models--Qwen--Qwen3-32B/snapshots/*/ | awk '{s+=$5} END {printf "%.1f GB\n", s/1e9}'
```

Model sizes: Qwen3-8B about 16 GB, 14B about 28 GB, 32B 65.5 GB (measured).

## c. Check the GPU

```bash
scripts/cluster/submit.sh --hours 1 --name check scripts/cluster/check_gpu.py                       # Qwen3-32B
scripts/cluster/submit.sh --hours 1 --name bench scripts/cluster/bench_model.py --model qwen3-32b     # the speed test
```

The log shows the GPU, the load time and a short answer about "Attention Is All You Need".

## d. Run a stage

Every run is a batch job through `submit.sh` (`--help` lists the options; `--hours` is 1 to 8, more is
refused because Slurm would keep the job pending for ever). Before submitting, it brings the clone up to
date with plain git only, since a login node never runs our Python (user, 2026-10-15: the login node killed
`push_results.py --sync` three times): `git fetch`; refuse while code files are uncommitted or while a complete
run folder is not committed (a job's publish failed: `sync.sh`, section e); put back `data/INDEX.md` when a
running job rewrote it (every publish rebuilds it); `git push` the clone's own commits (results committed by
jobs); `git pull --ff-only` GitHub's new commits; then give the job that commit. When both the clone and GitHub
have new commits, the push is rejected and it refuses: only a rebase joins them, and that is `sync.sh`'s CPU
job. When the push fails for another reason (the key, the network), the clone still has GitHub's code, so the
job is submitted and the results wait for the next `submit.sh` or `sync.sh`. Code is changed on the laptop and
pushed, never in the clone.

Each job runs its own snapshot of that commit (since 2026-10-15). When the job starts, `job.sh` makes a git
worktree of the clone at the submitted commit in `~/elm_jobs/<job id>` (a chain: one per array, reused by
every task), without `data/`; python runs there and imports `elm` from the snapshot's `src/`, while every
run folder, split and `data/INDEX.md` is read and written in the clone (`ELM_DATA_ROOT`, read by
`common/config.data_root()`). Example: job A is submitted at commit `3d63b6c` and waits in the queue; you
push new code from the laptop and submit job B, whose sync pulls it into the clone; job A still runs
`3d63b6c` from `~/elm_jobs/<A>`, job B runs the new commit, and both write into
`~/Enhancing_LLM_Memory/data/runs/`. So syncing and submitting while other jobs are queued or running is
safe. The snapshot is removed when the job (or the whole chain) ended well, and kept after a failure.

The GPU: `--gpu h200` (the default, `--gres=gpu:h200:1`, 143 GB) or `--gpu a100`
(`--gres=gpu:a100:1 --constraint=a100@80g`: only the 80 GB A100, which holds Qwen3-32B; the 40 GB one does
not). The job log's second line says which one was asked for, and `nvidia-smi` shows the one granted. The RAM:
`--mem SIZE` (sbatch `--mem`, e.g. `--mem 64G`; without it job.sh's own 48 GB apply). A vectors run goes in two
jobs with `--checks-job`: the GPU job runs `scripts/vectors/build.py ... --no-checks` (differences, states,
vectors, typical norm; run.json `partial`), and a CPU job on partition short (2 h, 4 CPUs, 16 GB; log
`<name>_checks_<jobid>.log`) waits for it (`afterok`) and runs the same command with `--checks-only` (the checks
and the README from the same commit, no model). The checks are 20 minutes and more of CPU work on 2,840 papers,
and a GPU idle that long gets the job cancelled by Research Computing (warning of 2026-10-15 on job 11101909).

A run is written by one process at a time: a stage holds a claim on its run folder
(`data/cache/claims/<stage>/<run id>.claim.json`, git-ignored, removed when the process ends), and the same
command started a second time stops with "is being written by" until the first one ends.

The smoke test first, on the real model with 5 papers and its own tag (about 15 GPU minutes, most of it
loading Qwen3-32B; it checks that the stage runs end to end and that the answers parse):

```bash
scripts/cluster/submit.sh --hours 1 --name smoke-measure scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml --limit 5 --tag smoke-measure
```

Look at its answers (they must be `Name; Name; Name` with no extra words):

```bash
head -n 3 data/runs/filter/*_qwen3-32b_smoke-measure/open_results.jsonl
```

Then the real run. Work longer than 8 hours runs as a chain: `--chain N` submits N jobs that run one
after another, each continuing the same run folder (the stages skip what is done). Choose N = estimated
hours / 8, rounded up, plus one. What `job.sh` does with the jobs still waiting depends on how the
command of a task ended:

| The command | Example | The waiting tasks |
|---|---|---|
| ended normally, every run the chain wrote complete (run.json status), or it wrote none | the measure run finished in task 1 | cancelled: nothing is left to do |
| ended normally, a run partial or started | a stage that stops with status partial | kept: the next task continues the run |
| was killed (exit 143 SIGTERM, 137 SIGKILL) | the 8-hour limit, `scancel`, the memory limit | kept: the next task resumes the run |
| failed with any other exit status | a Python error, a refused run (other settings, another writer) | cancelled: each would load the model and fail the same way; the job ends FAILED |

A `job.sh: STOP` before the command (no environment, code changed) cancels nothing: each waiting task
stops the same way within seconds. A Python error caused by one bad node (a CUDA error) also cancels the
chain: submit it again. `--mail` sends an e-mail when a job ends or fails. A second job next to one that is
queued or running is submitted like any other: each runs its own snapshot.

```bash
scripts/cluster/submit.sh --chain 2 --mail --name v3-measure scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml
```

**Shards: several GPUs at once.** A stage whose papers are independent (Step 1's measure path, gap, steer; not
vectors, which needs every build paper together) runs faster as N jobs at the same time than as a chain, and
the account may use several GPUs (experiments.md). `--shards N` submits N GPU jobs, each the same command with
`--shard K/N` (shard K answers papers K, K+N, K+2N, ... so every shard spans every citation bin, and writes its own
folder `<date>_<model>_<tag>.shard<K>of<N>/`), plus one CPU job on partition `short` that waits for all N to end
well (`afterok`) and runs the same command with `--merge-shards N` from the same commit: it merges the shard
folders into `<date>_<model>_<tag>/`, the run every later stage reads (a shard folder is refused as an upstream:
"merge the shards first"), rebuilds its summary and publishes it. Choose N so that one shard fits in one job:
N = estimated hours / 7, rounded up, at least 2. When even N shards are too long for one job each (a steer run of
the full design: hundreds of GPU hours a shard, and the account runs about 4 GPUs at once), add `--chain M`: every
shard is then a chain of M tasks that resume it, and the merge waits for every task to end (`afterany`: a chain's
waiting tasks are cancelled once its run is complete) with the shards' time limit (the merge streams the rows:
common/shard_merge.py). Logs: `~/elm_logs/<name>_shard<K>_<jobid>.log` (a chain: `<name>_shard<K>_<arrayid>_<task>.log`)
and `<name>_merge_<jobid>.log`; the merge job's log ends like any job's. The 8 hours are partition `gpu`'s limit
(`sinfo`: 8:00:00, checked 2026-10-18); `courses-gpu` allows 24 hours but holds only P100 16 GB and V100 32 GB cards, too
small for Qwen3-32B on one card, and the V100 has no fast bf16. Shard jobs that Slurm places on one node kill each
other when one ends (next paragraph); `--pack` (one job with N GPUs) would avoid it, but partition gpu's QOS allows
1 GPU per job (MaxTRES gres/gpu=1, 2026-10-18), so there the shards run as separate jobs and a chain's next task
resumes a killed shard.

```bash
scripts/cluster/submit.sh --shards 3 --mail --name v3-measure scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml
```

**Two jobs of ours on one node: when one ends, the other is killed** (found 2026-10-18, gap shard 3). Research
Computing's epilog (`/etc/slurm/epilog.d/00-slurm.epilog.clean.sh`) runs when a job ends: it asks
`squeue --user=<you> --node=localhost` for other jobs of yours on the node, and when it finds none it runs
`pkill -KILL -U <you>`. `--node=localhost` matches no node name (checked on the login node: empty; `--node=d1028`
lists the job), so the check always finds none and every process of yours on that node dies (SIGKILL, exit 0:9,
the batch step CANCELLED), whatever job it belongs to. Slurm packed all four gap shards on d1028. The way around it
until Research Computing fixes it would be `--pack` (next paragraph), on a partition that allows several GPUs per
job (partition gpu does not): the shards of a run go into one job, one process per
GPU, and the epilog runs only when that whole job ends. A pack of 4 takes all 4 GPUs partition gpu gives us, so no
other GPU job of ours can share its node; separate shard jobs, or a smaller pack next to another GPU job of ours,
can still meet the problem (a chain recovers: the next task resumes; a single job does not).

**`--pack`: the shards in one job.** `--shards N --pack` submits ONE GPU job with N GPUs instead of N jobs (N up to
4: env.sh `ELM_GPU_MAX_GPUS`, partition gpu's QOS, sacctmgr 2026-10-18), plus the same merge job. submit.sh passes N
as `ELM_PACK=N` with the command as typed (one command line, no `--shard`); job.sh starts the command N times at
once, process K with `--shard K/N` on the K-th GPU of the job (`CUDA_VISIBLE_DEVICES`, which Slurm sets to 0 to N-1
when the job is confined to its cards), each with its own log `~/elm_logs/<name>_shard<K>_<jobid>.log` (a chain:
`<name>_shard<K>_<arrayid>_<task>.log`). A job that sees fewer GPUs than N stops before anything runs (a STOP:
nothing is cancelled). When all N have ended, job.sh forms one status from the N, applies the table above once, and
publishes once:

| The N shards | Example | The job's status | The waiting tasks |
|---|---|---|---|
| one failed with a Python error | shard 2 exits 1, the others 0 or 143 | that error (the first in shard order; its last 5 log lines go into the job log) | cancelled |
| none failed, one or more killed | the 8-hour limit | 143 (or 137) | kept |
| all ended normally | every shard wrote all its rows | 0 | cancelled when every shard run is complete, else kept |

A failed shard does not stop the others (they run to their end, as separate jobs would), and a shard that ends first
leaves its GPU idle until the others end. RAM: `--mem`, else N x job.sh's 48 GB; CPUs: N x job.sh's 4. With
`--chain M` the packed job is one array of M tasks, each resuming all N shard runs; it counts as M of the 8 submitted
jobs, not N x M. It starts only when one node has N free cards of the type (how long that takes: not measured).
With `--only-shards K,...` a packed job runs only those shards of the N, one GPU each (at least 2): submit.sh passes
`ELM_PACK=<their number>`, `ELM_PACK_SHARDS=K:K:...` and `ELM_PACK_OF=N`, and job.sh runs the k-th listed shard,
`--shard K/N`, on the k-th GPU. So a run's 16 shards fill two 8-card nodes (AICR, 2026-12-07:
`--shards 16 --pack --only-shards 1,...,8` and `9,...,16`); as for any `--only-shards` without `--merge-after`, no
merge and no backup are queued.

```bash
scripts/cluster/submit.sh --gpu a100 --shards 4 --chain 2 --name steer-full2-knr scripts/steer/run.py --exp config/experiments/steer_full.yaml --vectors-runs vectors/caa/2026-10-18_qwen3-32b_full2_knr --tag full2_knr   # the run of 2026-10-18 (docs/runs/full_design.md 5); add --pack only on a partition that allows 4 GPUs per job
```

If one shard fails (a Python error, or killed at its time limit), the merge job never starts (Slurm removes it:
`--kill-on-invalid-dep`; with `--chain` the merge waits with `afterany`, so it starts and refuses: "shard K of N is not
complete"), and the other shards still finish and publish their folders (a packed job: at its end). Partition gpu
takes at most 8 submitted jobs per user (every chain task counts; env.sh `ELM_GPU_MAX_SUBMIT`): submit.sh refuses more, and a submission whose sbatch
fails half-way cancels what it had already submitted. Fix the cause, then
submit the whole command again on the same day: the complete shards are reported and left alone, the failed
one continues, and a new merge job follows. On a later day, submit the same command (or the same `--job` spec) again
with `--run-date <the run's first day>` (since 2026-10-19): it continues the same shard folders. A CAA stage that
takes `--run-dir` can also be run by hand for the missing shard, then `--run-dir <merged folder> --merge-shards N`; an
experiment's scripts (gen_select) take `--run-date` through submit.sh only. When code that can change the rows
changed in between, the command is typed out with `--accept-code-change REASON` (a job spec cannot carry it).

Model names are the keys of `config/models.yaml` (`qwen3-32b`); everything else the run needs is in its
experiment file (`config/experiments/`), and a flag on the command line overrides the file.

**Job specs: a job written once, the platform chosen at submission.** `submit.sh --job <file>` reads the script, its
arguments and the resources from a spec instead of the command line; an option given on the command line wins over the
spec's value (`--partition`, `--run-date`, `--after`, `--no-backup` and `--platform` are typically the ones given there).
A spec holds only comments, blank lines and `JOB_<NAME>=` assignments of one word, `JOB_ARGS` one bracketed array
(submit.sh refuses anything else); `JOB_PACK=1` and `JOB_CHECKS=1` have no command-line negation. An experiment's specs
live in its `jobs/` folder (structure.md section 6); CAA has none yet. gen_select/jobs/sample_t07_p08_k20.job, without its
comments:

```bash
JOB_SCRIPT=gen_select/scripts/sample/run.py
JOB_ARGS=(--exp sample_t07_p08_k20.yaml)
JOB_GPU=h200
JOB_HOURS=8
JOB_CHAIN=3
JOB_NAME=gen-select-sample-t07-p08-k20
```

```bash
scripts/cluster/submit.sh --partition gpu-short --hours 2 --chain 6 --job gen_select/jobs/sample_t07_p08_k20.job --dry-run
```

The sbatch commands are exactly those of the same options typed out (tests/scripts/cluster/test_submit_spec.py checks it).

**An experiment's jobs** (a script under a folder registered in `experiments.txt`, structure.md section 6). submit.sh
tells the job its experiment (`ELM_EXPERIMENT`) and gives it the last commit of `core/` and that folder (their data/
left out; a CAA job keeps CAA's code commit); job.sh puts the snapshot's `core/src` and `<name>/src` on the path,
checks that `shared_core` and the experiment are imported from the snapshot, points `CORE_DATA_ROOT` at the clone's
`<name>/`, so the results land in the clone's `<name>/data/runs/`, and publishes them with
`core/scripts/push_results.py --experiment <name>`; the backup job runs `core/scripts/backup.py --experiment <name>`.
The snapshot leaves out every `data/`: the root's, `core/`'s and each experiment's.

Watch it (never keep an interactive session open just to wait):

```bash
squeue -u feng.yi3
tail -n 20 ~/elm_logs/v3-measure_<arrayid>_<task>.log
```

The other stages run the same way (`scripts/gap/run.py`, `scripts/vectors/build.py`,
`scripts/steer/run.py`; their options are in each script's `--help` and in the stage READMEs).

A GPU submission also queues a backup job that sends the complete runs to Hugging Face when the last job ends
(`--no-backup` leaves it out; docs/offsite_data.md).

**HyperQueue: one task list for every partition** (user, 2026-11-12: get cards on every partition at once, and
whoever gets a card runs the most urgent job; tried on CPU nodes that day, not yet on a GPU). HyperQueue (`hq`,
v0.27.0, one static binary in `~/bin/hq-v0.27.0/`; no Python package, nothing in `~/.local`) keeps a list of tasks and
submits Slurm jobs itself ("allocation queues", one per partition and card) while tasks wait; the worker inside such a
job takes the waiting task of the highest priority that fits it, runs it, takes the next, and leaves after a short
idle time. `submit.sh --hq [--priority N] [--min-minutes M] [--gpu h200|a100] ...` puts a job on the list instead of
calling sbatch (its `--help`): the task is the same job.sh with the same snapshot, publish and run date, named by a
key (`hq_<date>-<time>_<name>_<pid>`: snapshot `$ELM_JOBS/<key>`, log `~/elm_logs/<name>_<key>_<start>.log`, its own
copy of job.sh `~/elm_logs/job_<key>.sh`, taken at submission and removed with the snapshot), and its backup runs at
the end of the task, whatever the command's outcome. A task cut by its worker's time limit goes back on the list and the next worker
resumes the run, so a 1-hour partition can carry a long resumable run in pieces; `--min-minutes` keeps a task away
from a worker with less time left. `--gpu a100` asks for 80 GiB, which an H200's worker has too; `--gpu h200` for
141, the H200 only (platforms/explorer.sh `elm_hq_vram`; a queue's workers declare `--resource "vram=sum(141)"` or
`sum(80)`). `--gpus N` asks for N cards and N times the card's memory (Llama 3.3 70B in bf16, about 141 GB:
`--gpu h200 --gpus 2`, `gpus/nvidia=2` and `vram=282`), which only a worker started on two cards has, e.g.
`sbatch --partition=gpu-short --account=cs7980.202710 --gres=gpu:h200:2 --cpus-per-task=8 --mem=96G --time=02:00:00 --wrap "$HOME/bin/hq-v0.27.0/hq worker start --cpus 8 --resource \"gpus/nvidia=[0,1]\" --resource \"vram=sum(282)\" --time-limit 1h58m --idle-timeout 10m --on-server-lost finish-running"`
(platforms/explorer.sh: gpu-short's QOS allows 2 GPUs per user; gpu's and gpu-interactive's 1 GPU a job, sacctmgr
2026-10-18 and 2026-11-11).

| Step | Command (login node; `HQ=~/bin/hq-v0.27.0/hq`) |
|---|---|
| The server, once (it stays in tmux; `--journal` restores waiting tasks and queues after a restart) | `tmux new -d -s hq "$HQ server start --journal ~/hq/journal.bin"` |
| A queue, e.g. the H200 on gpu-short (never without `--no-dry-run`: hq would submit a test job) | `$HQ alloc add slurm --name gpu-short-h200 --time-limit 2h --backlog 1 --max-worker-count 2 --idle-timeout 2m --cpus 4 --resource "gpus/nvidia=[0]" --resource "vram=sum(141)" --no-dry-run -- --partition=gpu-short --gres=gpu:h200:1 --account=cs7980.202710 --cpus-per-task=4 --mem=48G` (declare the card and the CPUs: a queue that declares only vram submits one allocation until its first worker connects, 2026-11-12) |
| A pool: cards kept for one line of work (`submit.sh --hq --pool <name>`; the platform file's `ELM_HQ_POOLS`). Its workers declare `pool<name>` and no `vram`, so no other task runs there; the name is letters and digits only, since hq v0.27.0 refuses a resource name with `_` or `-` (`pool_rtx=1` refused, `poolrtx=1` accepted, AICR 2026-12-09). On Explorer, pool ta (the H200 on partition gpu under the account cs5180.202710-staff; user, 2026-11-12/13) is listed in platforms/explorer.sh, but NO poolta queue or worker exists: queue 12 gpu-h200-ta and the manual workers on that account declared `vram=sum(141)` (docs/runs/gpu_log.md, 11-13 and 11-17), and no task ever used `--pool ta`. A `--pool ta` task is accepted and waits for ever until a queue like the one on the right is added | A poolta queue would be (not added): `$HQ alloc add slurm --name gpu-h200-ta --time-limit 8h --worker-time-limit 7h58m --backlog 4 --max-worker-count 4 --idle-timeout 2m --cpus 4 --resource "gpus/nvidia=[0]" --resource "poolta=sum(1)" --no-dry-run -- --partition=gpu --account=cs5180.202710-staff --cpus-per-task=4 --mem=48G --gres=gpu:h200:1` |
| What waits and runs | `$HQ job list`, `$HQ worker list`, `$HQ alloc list`, `$HQ alloc info <queue>` |
| Stop it taking cards | `$HQ alloc remove <queue>` (`--force` while one of its jobs runs); `$HQ job cancel <id>` |

Found in the CPU trial (partition short, 2026-11-12): a worker on a compute node reaches the server on a login node,
and the client works from both login nodes; a task cut at its worker's time limit started again in the next
allocation; of two waiting tasks the one of higher priority ran first; a task asking for more time than the queue's
limit stayed waiting and caused no further allocation; after a server restart the waiting tasks and the queues were
back (finished tasks are no longer listed). On a GPU (2026-11-12, partition sharing's H200s): the worker found its card, 16 tasks ran through `submit.sh --hq`, and the
10% round's four tasks finished after two cuts each (docs/runs/gpu_log.md). The queue's `--max-worker-count` and `--backlog`
stay at or under the partition's per-user limits (gpu-short 2 running and 8 submitted, gpu-interactive 2 and 4,
sharing 2 and 4, gpu 4 and 8). Not on Delta, which charges every GPU hour.
On AICR (2026-12-09, user: "use HyperQueue"): the same binary (copied from Explorer, sha256 checked), its server in
the tmux session hq on AICR's login node, started as `~/bin/hq-v0.27.0/hq server start --host 172.23.1.11
--client-port 34646 --worker-port 34647 --journal ~/hq/journal.bin`. The host is the login node's internal address
(InfiniBand ib0; 172.21.1.11 on bond0 works too if ib0 is down), given as an IP: without it the server advertised the
public 192.69.103.11, which compute nodes cannot reach (workers "Connection timed out", Slurm 2108817-2108819), and
the name `login` resolves to that public address on compute nodes. No allocation queue: a worker is an sbatch job
submitted by hand (e.g. a whole b200-fullnode node: `--resource "gpus/nvidia=[0,1,2,3,4,5,6,7]" --resource "vram=sum(1432)"`, 8 x 179), and
`submit.sh --platform aicr --hq --gpu b200` asks for one card and 179 GiB (platforms/aicr.sh). A queued sbatch job
runs the commit it was submitted with; a queued worker runs whatever tasks are on the list when it starts.
AICR's RTX PRO 6000 (`--gpu rtx6000`; 96 GB a card: Qwen3-32B fits on one, Qwen2.5-72B does not; gres
`gpu:rtx_pro_6000`, 8 a node, nodes a0001-a0017, each with 128 CPUs and 2,321,574 MB RAM; partitions rtx-batch up to
24 h, QOS 32 GPUs per user, and rtx-devel up to 4 h, 2 GPUs per user; sinfo, scontrol, sacctmgr 2026-12-09). A packed
8-card job (`--shards 8 --pack`: 384G and 32 CPUs, which a node holds) fits on rtx-batch only. Its HyperQueue workers are pool rtx
(platforms/aicr.sh `ELM_HQ_POOLS`): an RTX worker on n cards declares `--resource "gpus/nvidia=[0..n-1]" --resource
"poolrtx=sum(n)"` and NO vram. That is what keeps the two apart: a B200 task asks for vram, which an RTX worker lacks,
and a task of `submit.sh --platform aicr --hq --gpu rtx6000 --pool rtx` asks for `poolrtx=1`, which a B200 worker
lacks (`--hq --gpu rtx6000` without the pool is refused). A worker on one RTX card for 2 hours:

```bash
sbatch -p rtx-batch -A p2026_0141_neu --gres=gpu:rtx_pro_6000:1 --cpus-per-task=4 --mem=120G --time=02:00:00 --wrap "$HOME/bin/hq-v0.27.0/hq worker start --cpus 4 --resource \"gpus/nvidia=[0]\" --resource \"poolrtx=sum(1)\" --time-limit 1h58m --idle-timeout 10m --on-server-lost finish-running"
```

The code guarantees only that pool rtx tasks stay on RTX workers (and B200 tasks on B200 workers); a Qwen3-32B job
submitted with `--gpu b200` would still run on a B200. The user's rule that the B200 is for Qwen2.5-72B only is kept by
submitting every 32B job with `--gpu rtx6000 --pool rtx` (or `--gpu rtx6000` through sbatch).

## e. Results: from the job to GitHub to the laptop

1. Every run folder is written in the clone, in the home folder, which is never purged.
2. At the end of a job, `job.sh` commits the complete run folders that job wrote, with `data/INDEX.md`, and
   pushes them if that is a fast-forward of GitHub's `main`. It commits on top of whatever the clone holds
   then, including commits a sync pulled while the job ran. Only a push from the laptop that the clone has not
   pulled yet prevents the push; the commit then waits in the clone, and the next `submit.sh` (or a sync by
   hand) rebases and pushes it. GitHub refuses a push over 2 GB, so commits and pushes
   carry at most 1.5 GB of files each (`Results: <run> (part 2 of 3)`); a run's `run.json` is in its last
   commit, so on GitHub a run folder becomes a run only when all its files are there. By hand on the cluster,
   the publish is a CPU job, never a login-node command (the login node kills our Python: 2026-10-15, exit 137
   three times); jobs may be queued or running meanwhile (a run they are still writing is not complete, so it
   is not committed). From a login node:

   ```bash
   cd ~/Enhancing_LLM_Memory && scripts/cluster/sync.sh      # log: ~/elm_logs/sync_<jobid>.log
   ```

   It submits `sbatch --partition=short --account=cs7980.202710 --time=00:30:00 --cpus-per-task=2 --mem=8G
   --job-name=elm_sync --chdir=$ELM_JOBS --output=$ELM_LOGS/sync_%j.log --wrap 'cd ~/Enhancing_LLM_Memory &&
   source scripts/cluster/env.sh && PYTHONPATH=core/src:<name>/src python core/scripts/push_results.py --experiment
   <name> --commit && ... &&
   python scripts/cluster/push_results.py --sync'`: first each registered experiment commits its own complete runs
   and its `offsite.csv` (no fetch, rebase or push), then CAA's sync commits every complete CAA run folder not
   committed yet, rebuilds `data/INDEX.md`, rebases every commit onto GitHub's `main` once and pushes once (so
   neither publish meets the other's uncommitted files; tests/scripts/cluster/test_sync.py runs it with a laptop
   push meanwhile);
   the log's last lines say what was committed and whether it is on GitHub. It is needed when `submit.sh`
   refuses (complete runs not committed; both sides with new commits) and after a job's "NOT pushed" when
   GitHub has new commits meanwhile. On a login node, git alone: `git pull --ff-only origin main`, `git push
   origin main` (what `submit.sh` does).

3. On the laptop, commit your own work first, then bring the results in with the same command:
   `.venv/bin/python scripts/cluster/push_results.py --sync`. It commits the laptop's own finished runs,
   rebases onto GitHub (a conflict in `data/INDEX.md` is solved by rebuilding it from the run cards) and
   pushes. It changes nothing while code files are uncommitted. A plain `git pull` can refuse, because
   every run rewrites `data/INDEX.md`.
4. Not in git, kept in the clone: files over 95 MB (GitHub refuses files over 100 MB) and the per-paper
   tensors `diffs_*.pt` and `states_tune.pt` (`.gitignore`). A file over 95 MB is listed in its run's
   `not_in_git.txt` (also in the job log and the commit message), and every stage that reads that run
   stops with a message until the file is there. Copy it in the laptop's terminal (it asks for the
   cluster password), for example:

   ```bash
   rsync -av feng.yi3@login.explorer.northeastern.edu:Enhancing_LLM_Memory/data/runs/gap/<run id>/candidate_logp.jsonl \
     /Users/hanafeng/Desktop/NEU/Capstone/Enhancing_LLM_Memory/data/runs/gap/<run id>/
   ```

A run that is not complete is never committed; a chain's last task commits the whole run. In
`data/INDEX.md` such a run has no link and says "not in git; status partial" (its folder is not on GitHub).
A sharded run (section d): each shard job commits and pushes its own folder (`<tag>.shard<K>of<N>`, shown in
`data/INDEX.md` as "`<stage>, shard K of N`"), and the merge job commits and pushes the merged run
("`<stage>, merged from N shards`"); the shard folders stay in git as the raw data.
Every commit holds only the paths it publishes, and its `run.json` names the last commit that changed code
(`git_commit`), which is on GitHub and never rewritten by a later sync.

## f. If something goes wrong

- **`job.sh: STOP: ... is not set: submit jobs with scripts/cluster/submit.sh`**: the job was submitted with
  a bare `sbatch`, or by the submit.sh of before 2026-10-15. Submit it with today's `submit.sh`.
- **`job.sh: STOP: $ELM_JOBS/<id> holds commit X, not Y`** or **`... is not a git worktree`**: a folder of
  that name is left from something else. Remove it (below) and submit again.
- **`job.sh: STOP: code files in the snapshot ... differ from its commit`**: someone edited code in a kept
  snapshot between two tasks of a chain. Remove the snapshot and submit again; code changes are made on the
  laptop.
- **`submit.sh: code files in ... differ from its commit`**: someone edited code in the clone. Restore the
  files (`git restore <file>`).
- **Kept snapshots** (a failed job keeps its `$ELM_JOBS/<id>` for a look; a job killed by `scancel` or the
  last time limit keeps it too): list them with `git -C ~/Enhancing_LLM_Memory worktree list` and remove each
  one, once no job of that id is queued or running, with
  `git -C ~/Enhancing_LLM_Memory worktree remove --force <path>`, where `<path>` is the snapshot's path as
  `worktree list` prints it (usually `~/elm_jobs/<id>` on Explorer, `/work/neu/p2026_0141_neu/$USER/elm_jobs/<id>` on
  AICR; a task submitted from a shell that still exported an older ELM_JOBS has its snapshot there). For a HyperQueue task (`<id>` is its key,
  `hq_...`) also remove its copy of job.sh, `~/elm_logs/job_<key>.sh`. A snapshot folder deleted by hand
  (`rm -rf`) leaves a note in `.git/worktrees/`; `git -C ~/Enhancing_LLM_Memory worktree prune` clears it.
- **`job.sh: STOP: no environment`**: build it (section b).
- **`job.sh: STOP: python imports elm from ..., not from the snapshot .../src`**: something in the
  environment puts another copy of the code before the job's PYTHONPATH (the snapshot's `src/`): run
  `setup_env.sh` again from this clone (section b). The line `elm: ... | model cache: ...` of every job log
  shows both places.
- **A model is missing**: jobs never download (`HF_HUB_OFFLINE=1`); run `download_models.sh` (section b).
- **"NOT pushed" at the end of a job**: the results are committed in the clone; the next `submit.sh` pushes
  them with plain git, or `sync.sh` (a CPU job) when GitHub has new commits meanwhile. If the key is refused,
  check the deploy key on GitHub (section a).
  A job that wrote no run (a check, the speed test) pushes nothing; its last line says whether the node
  reaches GitHub ("GitHub: reachable" or "NOT reachable").
- **"NOT pushed" during `submit.sh`**: the push failed for a reason other than new commits on GitHub (the
  clone has GitHub's code), so the job is submitted; the results wait in the clone. If it repeats, read the
  push error (a refused deploy key: section a).
- **`submit.sh` refuses: "complete runs ... are not committed"**: a job's publish failed after the run was
  complete. A login node never runs our Python, so run `scripts/cluster/sync.sh` (section e), wait for its
  log to end with "on GitHub", then submit again. Runs that jobs are still writing never block a submission.
- **`submit.sh` refuses: "the clone has N commit(s) that are not on GitHub ... and GitHub has M new
  commit(s)"**: jobs committed results here while the laptop pushed code; only a rebase joins the two, and
  that is `sync.sh`'s CPU job (section e). Then submit again.
- **A run "is being written by Slurm job ... pid ..."**: another job (or process) writes that run folder.
  Wait for it to end, or use another `--tag`. A claim whose job has ended is taken over without asking; one
  that cannot be checked (squeue failed, another host) is refused: if no process writes the run any more,
  delete the claim file the message names.
- **A run refuses to continue: "was written by the code of commit X, ... files that can change its rows
  differ"**: Python under `src/` or `scripts/` (not `scripts/cluster/`), `base.yaml`, `models.yaml`, a
  prompt or the run's own experiment file changed since the run started. Use a new `--tag`. A commit
  that only changes a README, another experiment file or a cluster script lets the run continue (a new
  segment in its run.json).
- **`push_results: a rebase is unfinished in ...`**: a sync was killed in the middle of its rebase.
  `git -C ~/Enhancing_LLM_Memory rebase --abort` puts the clone back where it was (the results commits are
  kept); then run the sync again (`sync.sh` on the cluster).
- **`push_results: .../.git/index.lock exists`**: a git command runs in the clone, or one was killed while
  it ran. If none runs (`ps -u $USER -o pid,etime,args | grep '[g]it '` shows nothing), delete it
  (`rm ~/Enhancing_LLM_Memory/.git/index.lock`) and run the sync again.
- **A stage stops because a run "has files that are not in git"**: copy the listed file from the cluster's
  clone (section e, point 4).
- **`submit.sh` refuses because "jobs of the old kind ... are queued or running from this clone"**: a job
  submitted before 2026-10-15 works in the clone and runs its code, so the sync must not change it. Wait for
  it, or add `--no-sync` (the new job then runs the clone's current commit).
- **`.git/elm-publish.lock` is held**: a job is publishing. The lock folder holds a file `owner` with the
  pid and host of the process that took it. A job and a sync both wait up to 5 minutes for it. A killed
  publish releases it (push_results.py turns SIGTERM into a normal exit); a lock whose owner no longer runs on
  the same host (SIGKILL, exit 137, leaves it behind) is taken over at once; a lock from another host (a job on
  another node) cannot be checked and is taken over after an hour. The message names the owner; if no job of
  ours publishes, `rm -r ~/Enhancing_LLM_Memory/.git/elm-publish.lock` and run again.
- **A sync stops with "rebase onto origin/main stopped on error: Your local changes ... would be
  overwritten"**: a running job wrote a run card (and so `data/INDEX.md`) during the rebase. The clone is
  back where it was and nothing is lost; run the sync again.
- **A chain's first task stops with `STOP`**: its waiting tasks stop the same way within seconds when they
  start (no GPU work is done); cancel them with `scancel <arrayid>` if you prefer.
- **A chain task fails with a Python error**: `job.sh` has cancelled the waiting tasks (section d); fix the
  cause on the laptop, push, and submit the chain again (it continues the same run on the same day).
- **A job is killed for memory** (exit 137, or `sacct` state OUT_OF_MEMORY): `job.sh` asks for 48 GB of RAM
  (Qwen3-32B loaded with 32 GB in the 2026-10-08 benchmark); submit again with `submit.sh --mem 64G` (or more).
  A memory kill cancels nothing, like a time limit, so each waiting task of the chain loads the model and is
  killed the same way; cancel them with `scancel <arrayid>` if you prefer. The vectors pilot jobs of 2026-10-15
  (2,840 and 946 build papers) were killed in the checks after writing every vector: since then the checks read
  the tensors one layer at a time, the log of the CPU part prints the process's peak memory, and the same
  command finishes such a run without a GPU (nothing is left for the model, so none is loaded).
- **"GPU idle for 15 min" mail from Research Computing**: a GPU job is in a CPU-only part (the vectors checks)
  and will be cancelled if it stays idle. Submit vectors runs with `--checks-job` (section d), which moves the
  checks into a CPU job; a run cancelled in the checks is finished by the same command (above).
- **The H200 is busy**: wait, or submit with `--gpu a100` (the 80 GB A100 also holds Qwen3-32B); never V100,
  T4 or `courses-gpu`.
- **A job ends at its time limit**: nothing is lost; the next job of the chain (or the same command
  submitted again on the same day) continues. On a later day, pass the run folder with `--run-dir`.
- **The merge job of a sharded run is gone** (`squeue` no longer lists it, no `_merge_` log): a shard job
  failed, so its `afterok` dependency could never be met and Slurm removed the merge job. Read the shard's
  log, fix the cause, and submit the whole `--shards N` command again on the same day (section d).
- **The merge job stops with "shard K of N is not complete" or "other settings"**: a shard was continued
  with other flags, or its folder holds a torn line; run that shard again with the same command (`--shard K/N`),
  then the merge (`--merge-shards N`, on a login node it is a CPU command of a few minutes).
