---
name: cluster
description: Use whenever work touches the Explorer HPC cluster for the Enhancing_LLM_Memory project ("cluster", "H200", "Explorer", "OOD", "submit a job", "sbatch", "run it on the GPU", "download the model"; the user often writes these in Chinese). Step-by-step playbook for connecting, checking the environment, getting the code there, submitting and chaining jobs, watching them, bringing results back through git, and rebuilding the environment or the model cache.
---

# Working on the Explorer cluster

The rules are in .claude/rules/cluster.md; read it first. This file is the procedure.

## 1. Connect
1. Open (or reuse) the shared tmux session the user watches: `tmux has-session -t gpu-jobs || tmux new-session -d -s gpu-jobs`; in it `ssh -o BatchMode=yes explorer` (no password: RC's key). Send each command with `tmux send-keys -t gpu-jobs '<command>' Enter` and read the result with `tmux capture-pane -p -t gpu-jobs`; tell the user `tmux attach -t gpu-jobs` (in Warp) to watch.
2. If the key login is refused: tell the user, wait a while and try once more. If it keeps failing, load the built-in-browser skill, open https://ood.explorer.northeastern.edu/pun/sys/shell/ssh/default and ask the user to log in there (never take or type the password); OOD Active Jobs and Files show jobs and logs, and an OOD interactive app (Desktop or JupyterLab on a compute node) gives a temporary terminal.

## 2. Check the state (light commands only; the layout is in docs/cluster_explorer.md, "Where things live")
- `squeue -u feng.yi3`, `ls ~/Enhancing_LLM_Memory ~/elm_logs ~/elm_jobs`, `tail -n 20 ~/elm_logs/<log>`, `git -C ~/Enhancing_LLM_Memory status --short`, `git -C ~/Enhancing_LLM_Memory worktree list` (the jobs' code snapshots).
- No clone or no deploy key yet: docs/cluster_explorer.md section a (the user adds the key on GitHub; never ask for a password or a token).
- The environment or the model missing in /courses/CS7980.202710/students/feng.yi3 (`envs/elm`, `hf_cache`): docs/cluster_explorer.md section b (`setup_env.sh`; copy or `download_models.sh`), and wait for the logs to end with "done".
- Avoid `du` on the model cache or the environment from the login node: on the network file system it can hang the terminal (2026-10-14). Sum the file sizes with `ls -lL ... | awk` instead.

## 3. Get the code there
- Code goes laptop -> GitHub -> cluster. `submit.sh` pulls it with plain git before every submission (a login node never runs our Python; it refuses when complete runs are not committed or when both sides have new commits: then `scripts/cluster/sync.sh`, a CPU job, commits, rebases and pushes); never edit code in the clone. Each job runs its own snapshot of the commit it was submitted from (~/elm_jobs/<job id>), so pulling or submitting while other jobs are queued or running is safe. Only a job of the old kind (submitted before 2026-10-15, its working folder is the clone in `squeue -o %Z`) makes the sync refuse; then wait or use `--no-sync`.

## 4. Submit
1. Show the user the command and the config first, and wait for a yes (experiments.md).
2. Smoke test first, on the real model: `scripts/cluster/submit.sh --hours 1 --name smoke-<name> <script> --exp <config> --limit 5 --tag smoke-<name>` (about 15 GPU minutes).
3. Real run. A stage whose papers are independent (Step 1 measure, gap, steer) runs in shards, several GPUs at once (experiments.md): `scripts/cluster/submit.sh --shards N --name <name> <script> --exp config/experiments/<file>.yaml`, with N = estimated hours / 7, rounded up (at least 2, at most 4: the GPUs partition gpu gives a user; more work: add `--chain M`): N single-GPU jobs with `--shard K/N` plus the CPU merge job that waits for them and writes the run the later stages read (docs/cluster_explorer.md d). Not `--pack`: partition gpu allows 1 GPU per job (2026-10-18; submit.sh refuses it). Two shards on one node may kill each other when one ends (Research Computing's epilog); a chain's next task resumes them. A stage that needs every paper together (vectors) runs as one GPU job plus the CPU job of its checks: `scripts/cluster/submit.sh --checks-job --name <name> scripts/vectors/build.py --exp config/experiments/<file>.yaml` (the GPU job gets `--no-checks`, the dependent CPU job on partition short `--checks-only`; the checks alone take 20 minutes and more of CPU, and Research Computing cancels a GPU job that sits idle that long), as a chain when the GPU part needs more than 8 hours: `--chain N` with N = estimated hours / 8, rounded up, plus one. On an 80 GB A100 instead of the H200: add `--gpu a100`. More RAM than job.sh's 48 GB: `--mem 64G`.
4. Tell the user the job ids (a sharded run: the N shard ids and the merge id; a vectors run: the GPU id and the checks id), the log paths (`<name>_shard<K>_<id>.log`, `<name>_merge_<id>.log`, `<name>_checks_<id>.log`), and how to watch them in OOD Active Jobs; write the row of docs/runs/gpu_log.md (one row per sharded run with every job id).

## 5. Watch
- Check `squeue` and the log tail at sensible intervals. Never keep an interactive srun open just to wait.

## 6. Results
- Every GPU submission also queues a backup job (`<name>_backup_<jobid>.log`) that sends the complete runs to Hugging Face when the last job ends (docs/offsite_data.md); read its last lines with the job's.
- The end of the job's log says whether its runs were committed and pushed. "NOT pushed": the next `submit.sh` pushes them with plain git; when GitHub has new commits meanwhile, run `scripts/cluster/sync.sh` on a login node (it submits `push_results.py --sync` as a CPU job on partition short; log `~/elm_logs/sync_<jobid>.log`). Never run `push_results.py` on a login node.
- The log's last lines say whether the code snapshot was removed or kept (after a failure). Remove kept ones once looked at: `git -C ~/Enhancing_LLM_Memory worktree remove --force ~/elm_jobs/<id>`.
- On the laptop: `.venv/bin/python scripts/cluster/push_results.py --sync` (a plain `git pull` can refuse because runs rewrite data/INDEX.md; docs/cluster_explorer.md e); check the run folder (run.json status "complete"). Files over 95 MB and the git-ignored tensors stay in the clone: rsync them only when needed (docs/cluster_explorer.md e).

## 7. Report
- What ran (job ids, hours used), what finished, where the results are, what failed and why.
