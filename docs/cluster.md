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
| The Python environment `envs/elm`, the model cache `hf_cache`, conda's package cache `conda_pkgs` | `/courses/CS7980.202710/students/feng.yi3` (the course folder) | you, the course staff, RC staff | when the course closes (after the final grades) |
| Nothing | `/scratch/feng.yi3` | only you | the first Tuesday of every month |

Sizes measured on 2026-10-14: Qwen3-32B 65.5 GB, the environment 7.1 GB, the home folder 0.8 GB before
the clone. The home folder holds at most 75 GB (RC documentation; `check-quota` did not answer that day),
so the model goes to the course folder. The Qwen3-0.6B model is no longer kept: smoke tests use Qwen3-32B
(user, 2026-10-14). No key or password ever goes to the cluster: `.env` stays on the laptop (it is not in
git), and the course folder holds nothing secret.

## What we know

- Login host `login.explorer.northeastern.edu`, user `feng.yi3`; web terminal: Open OnDemand shell
  (<https://ood.explorer.northeastern.edu/pun/sys/shell/ssh/default>).
- Partition `gpu`: batch jobs up to 8 hours, `--gres=gpu:h200:1`. Partition `gpu-interactive`: at
  most 2 hours and 1 GPU, for short checks only. `courses-gpu` is mostly P100 with 16 GB: too old.
- 2026-10-02: an H200 (143,771 MiB, CUDA 12.8) was granted within seconds on `gpu-interactive`.
- 2026-10-08: the environment works on an H200 and python exits normally in a batch job.
- Every job is charged to the account `cs7980.202710` (`ELM_ACCOUNT` in `scripts/cluster/env.sh`).
- 2026-10-14: GitHub is reachable from the login node and from a CPU compute node of partition `short`
  (SSH port 22 directly; HTTPS through the proxy 10.99.0.130:3128). A GPU node is not tested yet: the end
  of the first job shows whether its push worked.

| File in scripts/cluster/ | What it does |
|---|---|
| `env.sh` | Enter the environment: `source scripts/cluster/env.sh` (every job and every shell starts with it); defines the places above. |
| `setup_env.sh` | Batch job: build the environment with the exact versions of `elm.lock.txt`, install this project into it, check the versions. |
| `elm.lock.txt` | The environment's exact package versions (copied from the 2026-10-08 environment). |
| `download_models.sh` | Batch job: download model weights into the course folder's `hf_cache` (default Qwen/Qwen3-32B). |
| `check_gpu.py` | Short check of the environment, the GPU and the model cache (default `qwen3-32b`). |
| `bench_model.py` | The speed test of plan_v3_code.md section 9: seconds per letter question, open answer and candidate scoring, batched = unbatched check, on 50 real papers. |
| `submit.sh` | Bring the clone up to date, then submit a GPU job (or a chain of them) that runs one of our scripts. |
| `job.sh` | The body of every job that `submit.sh` submits (not called by hand): checks the code, runs, commits and pushes the results. |
| `push_results.py` | Commit and push run results (`--job` at the end of a job, `--sync` on a login node or the laptop). |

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
.../elm.lock.txt" and "done". The model is complete when its files add up to 65.5 GB:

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

Every run is a batch job through `submit.sh` (`--help` lists the options). Before submitting, it brings
the clone up to date (`push_results.py --sync`: results not on GitHub yet are pushed, the laptop's new
commits are pulled) and gives the job that commit; the job stops if the clone's code changed before it
started. Code is changed on the laptop and pushed, never in the clone.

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
after another, each continuing the same run folder (the stages skip what is done); when the run is
complete, the jobs still waiting are cancelled. Choose N = estimated hours / 8, rounded up, plus one.
`--mail` sends an e-mail when a job ends or fails. A second job next to one that is queued or running is
submitted with `--no-sync`: it then runs the same code, and the clone does not change under the first one.

```bash
scripts/cluster/submit.sh --chain 2 --mail --name v3-measure scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml
```

Model names are the keys of `config/models.yaml` (`qwen3-32b`); everything else the run needs is in its
experiment file (`config/experiments/`), and a flag on the command line overrides the file.

Watch it (never keep an interactive session open just to wait):

```bash
squeue -u feng.yi3
tail -n 20 ~/elm_logs/v3-measure_<arrayid>_<task>.log
```

The other stages run the same way (`scripts/gap/run.py`, `scripts/vectors/build.py`,
`scripts/steer/run.py`; their options are in each script's `--help` and in the stage READMEs).

## e. Results: from the job to GitHub to the laptop

1. Every run folder is written in the clone, in the home folder, which is never purged.
2. At the end of a job, `job.sh` commits the complete run folders that job wrote, with `data/INDEX.md`, and
   pushes them if that is a fast-forward of GitHub's `main`. Only a push from the laptop in the meantime
   prevents that (two jobs share the clone, so their commits follow each other); the commit then waits in
   the clone, and the next `submit.sh` pushes it. By hand, on a login node with no job of ours queued or
   running:

   ```bash
   cd ~/Enhancing_LLM_Memory && source scripts/cluster/env.sh && python scripts/cluster/push_results.py --sync
   ```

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

A run that is not complete is never committed; a chain's last task commits the whole run. Every commit
holds only the paths it publishes, and its `run.json` names the last commit that changed code
(`git_commit`), which is on GitHub and never rewritten by a later sync.

## f. If something goes wrong

- **`job.sh: STOP: the code ... is no longer that of commit ...`**: new code was pulled while the job
  waited in the queue. Submit it again (it then runs the new code).
- **`job.sh: STOP: code files differ from the commit`**: someone edited code in the clone. Restore the
  files (`git restore <file>`); code changes are made on the laptop.
- **`job.sh: STOP: no environment`**: build it (section b).
- **A model is missing**: jobs never download (`HF_HUB_OFFLINE=1`); run `download_models.sh` (section b).
- **"NOT pushed" at the end of a job**: the results are committed in the clone; the next `submit.sh` or
  `push_results.py --sync` pushes them. If the key is refused, check the deploy key on GitHub (section a).
  A job that wrote no run (a check, the speed test) pushes nothing.
- **A stage stops because a run "has files that are not in git"**: copy the listed file from the cluster's
  clone (section e, point 4).
- **`submit.sh` refuses because jobs of ours are queued or running**: wait for them, or add `--no-sync`
  to run the code they use.
- **`.git/elm-publish.lock` is held**: a job is publishing. A job waits up to 5 minutes for it; a sync,
  which runs only when no job of ours is queued or running, takes it over at once. A killed publish
  releases it (push_results.py turns SIGTERM into a normal exit); otherwise it is taken over after an hour.
- **A chain's first task stops with `STOP`**: its waiting tasks stop the same way within seconds when they
  start (no GPU work is done); cancel them with `scancel <arrayid>` if you prefer.
- **Loading Qwen3-32B is killed for memory**: `job.sh` asks for 48 GB of RAM (Qwen3-32B loaded with 32 GB in
  the 2026-10-08 benchmark); raise `--mem` there.
- **The H200 is busy**: wait; an A100 (`--gres=gpu:a100:1`) also fits 8B and 14B, never V100, T4 or `courses-gpu`.
- **A job ends at its time limit**: nothing is lost; the next job of the chain (or the same command
  submitted again on the same day) continues. On a later day, pass the run folder with `--run-dir`.
