# Running the GPU stages on the Explorer cluster

A how-to, one block at a time. The rules (what is allowed where, the monthly purge, the account)
are in [.claude/rules/cluster.md](../.claude/rules/cluster.md); the step-by-step procedure Claude
follows is the cluster skill ([.claude/skills/cluster/SKILL.md](../.claude/skills/cluster/SKILL.md)).
The layout of `/scratch/feng.yi3` is described in its own `README.md`.

Why the cluster: its H200 GPU has 143 GB of memory, so even Qwen3-32B fits without quantisation
(Colab's A100 with 40 GB only fits 8B and 14B).

## What we know

- Login host `login.explorer.northeastern.edu`, user `feng.yi3`; web terminal: Open OnDemand shell
  (<https://ood.explorer.northeastern.edu/pun/sys/shell/ssh/default>).
- Partition `gpu`: batch jobs up to 8 hours, `--gres=gpu:h200:1`. Partition `gpu-interactive`: at
  most 2 hours and 1 GPU, for short checks only. `courses-gpu` is mostly P100 with 16 GB: too old.
- 2026-10-02: an H200 (143,771 MiB, CUDA 12.8) was granted within seconds on `gpu-interactive`.
- 2026-10-08: the environment works on an H200 and python exits normally in a batch job.
- Every job is charged to the account `cs7980.202710` (`ELM_ACCOUNT` in `scripts/cluster/env.sh`).
- **All of /scratch is deleted on the first Tuesday of every month** (RC scratch policy): the
  environment, the model cache, the project copy and any results left there. After each purge,
  rebuild with `setup_env.sh` and `download_models.sh` (section b), and copy the project again
  (section a). Results must leave scratch as soon as a job ends (section e).

| File in scripts/cluster/ | What it does |
|---|---|
| `env.sh` | Enter the environment: `source scripts/cluster/env.sh` (every job and every shell starts with it). |
| `setup_env.sh` | Batch job: build or rebuild the Python environment `/scratch/feng.yi3/envs/elm` (and install this project into it). |
| `download_models.sh` | Batch job: download model weights into `/scratch/feng.yi3/hf_cache`. |
| `check_gpu.py` | One-minute check of the environment, the GPU and the model cache (a models.yaml name, default `qwen3-0.6b`). |
| `bench_model.py` | The speed test of plan_v3_code.md section 9: seconds per letter question, open answer and candidate scoring, batched = unbatched check, on 50 real papers. |
| `submit.sh` | Submit a GPU job (or a chain of them) that runs one of our scripts. |
| `job.sh` | The body of every job that `submit.sh` submits (not called by hand). |

## a. Get the project onto the cluster

On the laptop (the project goes to `/scratch/feng.yi3/Enhancing_LLM_Memory`; keep the `/` at the end
of both paths; run it again whenever the code changes -- only changed files are sent):

```bash
rsync -av --exclude .venv --exclude .cache --exclude .env --exclude __pycache__ --exclude .pytest_cache \
  --exclude .DS_Store --exclude '*.egg-info' --exclude data/cache \
  /Users/hanafeng/Desktop/NEU/Capstone/Enhancing_LLM_Memory/ feng.yi3@login.explorer.northeastern.edu:/scratch/feng.yi3/Enhancing_LLM_Memory/
```

**Never upload `.env`** (it holds the API keys; the GPU stages do not need it). Step 0 is already
done and `data/prepared/` is copied with the project; the old team's repo is not needed there.

## b. The environment and the models (once, and again after each purge)

On a login node, from the project folder:

```bash
cd /scratch/feng.yi3/Enhancing_LLM_Memory
sbatch scripts/cluster/setup_env.sh
sbatch scripts/cluster/download_models.sh                       # Qwen/Qwen3-0.6B and Qwen/Qwen3-32B
sbatch scripts/cluster/download_models.sh Qwen/Qwen3-8B         # another model
```

Wait until both logs (`/scratch/feng.yi3/logs/env_<jobid>.log`, `models_<jobid>.log`) end with
"done". Model sizes: Qwen3-8B about 16 GB, 14B about 28 GB, 32B about 64 GB.

## c. Check the GPU

```bash
scripts/cluster/submit.sh --hours 1 --name check scripts/cluster/check_gpu.py
scripts/cluster/submit.sh --hours 1 --name check32 scripts/cluster/check_gpu.py qwen3-32b
scripts/cluster/submit.sh --hours 1 --name bench scripts/cluster/bench_model.py --model qwen3-32b     # the speed test
```

The log shows the GPU, the load time and a short answer about "Attention Is All You Need".

## d. Run a stage

Every run is a batch job through `submit.sh` (`--help` lists the options). The smoke test first,
with the small model and 5 papers:

```bash
scripts/cluster/submit.sh --hours 1 --name smoke scripts/filter/run_local.py --exp config/experiments/filter_cluster_full.yaml --model qwen3-0.6b --limit 5
```

Look at its answers (they must be `Name; Name; Name` with no extra words):

```bash
head -n 3 data/runs/filter/*_qwen3-0.6b_smoke5/open_results.jsonl
```

Then the real run. Work longer than 8 hours runs as a chain: `--chain N` submits N jobs that run one
after another, each continuing the same run folder (the stages skip what is done); when the run is
complete, the jobs still waiting are cancelled. Choose N = estimated hours / 8, rounded up, plus one.
`--mail` sends an e-mail when a job ends or fails.

```bash
scripts/cluster/submit.sh --chain 4 --mail --name filter_cluster_full scripts/filter/run_local.py --exp config/experiments/filter_cluster_full.yaml
```

Model names are the keys of `config/models.yaml` (`qwen3-0.6b`, `qwen3-32b`); everything else the
run needs is in its experiment file (`config/experiments/`), and a flag on the command line
overrides the file.

Watch it (never keep an interactive session open just to wait):

```bash
squeue -u feng.yi3
tail -n 20 /scratch/feng.yi3/logs/filter_cluster_full_<arrayid>_<task>.log
```

The other stages run the same way (`scripts/gap/run.py`, `scripts/vectors/build.py`,
`scripts/steer/run.py`; their options are in each script's `--help` and in the stage READMEs).

## e. Bring the results back

As soon as a run is complete, on the laptop:

```bash
rsync -av feng.yi3@login.explorer.northeastern.edu:/scratch/feng.yi3/Enhancing_LLM_Memory/data/runs/ \
  /Users/hanafeng/Desktop/NEU/Capstone/Enhancing_LLM_Memory/data/runs/
```

Check the laptop copy (same number of files, `run.json` says `"status": "complete"`), then compare
the filter runs with `.venv/bin/python scripts/filter/compare_models.py`.

## f. If something goes wrong

- **A model cannot be downloaded inside a GPU job**: download it first with `download_models.sh` (b).
- **Loading Qwen3-32B is killed for memory**: `job.sh` asks for 48 GB of RAM (Qwen3-32B loaded with 32 GB in the 2026-10-08 benchmark); raise `--mem` there.
- **The H200 is busy**: wait; an A100 (`--gres=gpu:a100:1`) also fits 8B and 14B, never V100, T4 or `courses-gpu`.
- **A job ends at its time limit**: nothing is lost; the next job of the chain (or the same command
  submitted again on the same day) continues. On a later day, pass the run folder with `--run-dir`.
