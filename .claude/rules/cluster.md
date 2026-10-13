---
paths:
  - "scripts/cluster/**"
  - "docs/cluster.md"
---
# Using the Explorer cluster (rules; the step-by-step procedure is the cluster skill)

## Access
- Log in through the Open OnDemand shell (https://ood.explorer.northeastern.edu/pun/sys/shell/ssh/default) in the built-in browser. The user types the password in that terminal; never ask for it in chat and never type it.
- The terminal is the default for all cluster work. If the login fails, wait a while and try once more (2026-10-08: a later login reached a healthy login node). Only if it keeps failing, use OOD Active Jobs and Files to watch jobs and read logs, or an OOD interactive app as a terminal on a compute node.

## Login nodes
- Login nodes are for light work only: editing files, submitting jobs, short checks. Run heavy commands (pip install/uninstall, mass deletes, downloads, loading models) inside a batch job. (RC policy: jobs on login nodes get terminated; 2026-10-08: our pip runs there were killed silently.)

## Environment
- Everything lives under /scratch/feng.yi3; its README.md describes the layout. Every job and shell starts with `source scripts/cluster/env.sh`.
- Never run a bare `pip install`; never install into ~/.local. The environment changes only through scripts/cluster/setup_env.sh, which rewrites envs/elm.lock.txt. (2026-10-08: a job put 15 packages into ~/.local by mistake.)

## Monthly scratch purge
- ALL of /scratch is deleted on the first Tuesday of every month (RC scratch policy). Afterwards rebuild with setup_env.sh and download_models.sh.
- Results leave scratch as soon as a job ends. Never plan a job across the first Tuesday of a month.

## Jobs
- Long work runs as batch jobs through scripts/cluster/submit.sh: partition `gpu` (up to 8 h) with `--gres=gpu:h200:1`. `gpu-interactive` (2 h) is only for short checks.
- Work longer than one job runs as a serial job array (`--array=1-N%1`); each task resumes the same run (RC checkpointing guide).
- Every job writes its log to /scratch/feng.yi3/logs/<name>_<jobid>.log. An e-mail when a job ends or fails is optional (`--mail`).
- Every job uses the Slurm account cs7980.202710 (ELM_ACCOUNT in env.sh). The default account is cs5180.202710, so never rely on the default. (2026-10-08: decided by the user.)
