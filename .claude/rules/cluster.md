---
paths:
  - "scripts/cluster/**"
  - "docs/cluster_explorer.md"
---
# Using the Explorer cluster (rules; the step-by-step procedure is the cluster skill)

## Access
- Reach Explorer from the laptop with `ssh -o BatchMode=yes explorer` (RC's key ~/.ssh/feng.yi3-20261027T134554Z, in the cluster's ~/.ssh/authorized_keys; from 2026-11-06 Explorer takes keys only). Run cluster commands in the shared tmux session `gpu-jobs`, so the user can watch them in Warp (`tmux attach -t gpu-jobs`). Never ask for, type or store a password. (2026-10-28: user, "from now on ssh in and operate the GPU jobs directly", "I need to see your terminal operations")
- If the key login fails, the OOD shell (https://ood.explorer.northeastern.edu/pun/sys/shell/ssh/default) in the built-in browser is the fallback, where the user logs in; wait a while and try once more (2026-10-08: a later login reached a healthy login node); OOD Active Jobs and Files show jobs and logs, an OOD interactive app gives a terminal on a compute node.

## Login nodes
- Login nodes are for light work only: editing files, submitting jobs, short checks. Run heavy commands (pip install/uninstall, mass deletes, downloads, loading models) inside a batch job. (RC policy: jobs on login nodes get terminated; 2026-10-08: our pip runs there were killed silently.)
- A login node never runs our Python, not even push_results.py: on a login node only git (submit.sh's sync is plain git). The Python publish runs at the end of every job (job.sh), on the laptop, or on the cluster as a CPU job: scripts/cluster/sync.sh. (2026-10-15: user; the login node killed push_results.py --sync three times, exit 137, within 40 s.)

## Where things live (docs/cluster_explorer.md, "Where things live"; user, 2026-10-14)
- Home: the git clone ~/Enhancing_LLM_Memory (code, data/, every run folder), the deploy key ~/.ssh/elm_deploy, the logs ~/elm_logs, the jobs' code snapshots ~/elm_jobs/<job id>, the Hugging Face backup token ~/.config/elm/hf_token (write access to hanafeng/elm-data only; typed in by the user; docs/offsite_data.md). Nothing is installed in home.
- The course folder /courses/CS7980.202710/students/feng.yi3: the environment envs/elm, the model cache hf_cache (Qwen3-32B only; no 0.6B), conda's package cache. The course staff can read it: never put a key or a password there.
- /scratch is not used: ALL of it is deleted on the first Tuesday of every month (RC scratch policy).
- Every job and shell starts with `source scripts/cluster/env.sh`.
- Never run a bare `pip install`; never install into ~/.local. The environment changes only through scripts/cluster/setup_env.sh, which installs the versions of scripts/cluster/elm.lock.txt (in git). (2026-10-08: a job put 15 packages into ~/.local by mistake.)

## Code and results move through git
- Code is changed on the laptop and pushed; never edit code in the clone or in a snapshot. submit.sh brings it in with plain git (fetch, push the clone's own commits, fast-forward), refuses while the clone has uncommitted code or complete run folders nobody committed, or when both the clone and GitHub have new commits (then scripts/cluster/sync.sh rebases in a CPU job), and gives the job the clone's commit; job.sh runs that commit from the job's own snapshot (a git worktree in ~/elm_jobs/<job id>, without data/) and writes the results into the clone's data/ (ELM_DATA_ROOT).
- A job commits the complete run folders it wrote and pushes them when that is a fast-forward; the next submit.sh pushes the rest (plain git), or scripts/cluster/sync.sh when GitHub has new commits meanwhile. Syncing and submitting are allowed while jobs of ours are queued or running: a pull never changes their code (2026-10-15: user; this replaced "never sync while a job is queued or running"). Only a job of the old kind (submitted before 2026-10-15, working in the clone) still blocks a sync, which then refuses; a job next to it uses --no-sync.
- A snapshot is removed when its job or chain ends well and kept after a failure; remove kept ones with `git -C ~/Enhancing_LLM_Memory worktree remove --force ~/elm_jobs/<id>` (docs/cluster_explorer.md f).
- Files over 95 MB and the git-ignored per-paper tensors stay in the clone; rsync them to the laptop when they are needed.

## Jobs
- Long work runs as batch jobs through scripts/cluster/submit.sh: partition `gpu` (up to 8 h) with `--gpu h200` (default, `--gres=gpu:h200:1`) or `--gpu a100` (`--gres=gpu:a100:1 --constraint=a100@80g`, the 80 GB A100). `gpu-interactive` (2 h) is only for short checks.
- Work longer than one job runs as a serial job array (`--array=1-N%1`); each task resumes the same run (RC checkpointing guide).
- Every job writes its log to ~/elm_logs/<name>_<jobid>.log. Never pass `--mail` (no Slurm e-mail): the status is read with squeue / sacct and the logs. (2026-10-20: user, "no more --mail from now on, a pile of junk e-mail": every job I submitted with --mail, cancelled ones included, mailed the inbox, and Slurm mailed late array summaries; the commands written in older configs and docs still show --mail, leave it out when copying them)
- Jobs never download (job.sh sets HF_HUB_OFFLINE=1): models come only from download_models.sh.
- STRICT: model weights are NEVER downloaded onto the user's laptop, for any reason: not to relay them to a cluster, not to test, not "only the small one". Weights are downloaded only on a cluster, by that cluster's own download. When a cluster cannot download a model (a gated repository, a token without access), stop, tell the user what she must change (e.g. her Hugging Face token's settings), and wait; never route around it through the laptop. Only tokenizer and config files of a few MB may be read on the laptop for a check, into a scratch folder, deleted after. (2026-12-16: user, "write a strict rule: no downloading models onto the local computer!!!", after gpu-jobs started downloading Llama 3.1 8B onto the laptop to copy it to Explorer, 14 GB of a nearly full disk)
- Every job uses the Slurm account cs7980.202710 (ELM_ACCOUNT in env.sh). The default account is cs5180.202710, so never rely on the default. (2026-10-08: decided by the user.)
