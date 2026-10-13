---
name: cluster
description: Use whenever work touches the Explorer HPC cluster for the Enhancing_LLM_Memory project ("集群", "cluster", "H200", "Explorer", "OOD", "提交任务", "sbatch", "跑在 GPU 上", "下载模型"). Step-by-step playbook for connecting, checking the environment, getting the code there, submitting and chaining jobs, watching them, bringing results back, and rebuilding after the monthly scratch purge.
---

# Working on the Explorer cluster

The rules are in .claude/rules/cluster.md; read it first. This file is the procedure.

## 1. Connect
1. Load the built-in-browser skill, then open https://ood.explorer.northeastern.edu/pun/sys/shell/ssh/default.
2. Check that the browser pane is visible (tabs_context) and ask the user to type the password in the terminal. Never take the password in chat.
3. If the login is refused: tell the user, wait a while, and try once more. If it keeps failing, use OOD Active Jobs and Files to watch jobs and read logs, and offer an OOD interactive app (Desktop or JupyterLab on a compute node) as a temporary terminal.

## 2. Check the state (light commands only)
- `squeue -u feng.yi3`, `ls /scratch/feng.yi3`, `tail -n 20 /scratch/feng.yi3/logs/<log>`.
- If /scratch/feng.yi3/envs or hf_cache is missing (monthly purge): `sbatch scripts/cluster/setup_env.sh`, then `sbatch scripts/cluster/download_models.sh`, and wait for both logs to end with "done".

## 3. Get the code there
- Until git is set up: copy the project with the rsync command in docs/cluster.md (it leaves out .venv, .env and data/cache).
- After git is set up: the job runs `git pull` before it starts.

## 4. Submit
1. Smoke test first: `scripts/cluster/submit.sh --hours 1 --name smoke <script> --model qwen3-0.6b --limit 5`.
2. Real run: `scripts/cluster/submit.sh --chain N --name <name> <script> --exp config/experiments/<file>.yaml`, with N = estimated hours / 8, rounded up, plus one.
3. Tell the user the job id, the log path, and how to watch it in OOD Active Jobs.

## 5. Watch
- Check `squeue` and the log tail at sensible intervals. Never keep an interactive srun open just to wait.

## 6. Bring results back
- As soon as a run is complete: push it from the job (after git is set up) or rsync the run folder to the laptop. Confirm the laptop copy: same file count, run.json status "complete".

## 7. Report
- What ran (job ids, hours used), what finished, where the results are, what failed and why.
