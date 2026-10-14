#!/bin/bash
# The body of every GPU job; submit it with scripts/cluster/submit.sh (name, time, chain, account):
#   sbatch scripts/cluster/job.sh <script.py> [args]
# Checks the clone first: its code must be that of the commit submit.sh recorded ($ELM_COMMIT), with no local
# code changes. Enters the environment, runs `python <script.py> [args]`, then commits the complete run folders
# it wrote and pushes them if that is a fast-forward (push_results.py --job; otherwise the next sync does).
# In a job array (submit.sh --chain N) every task runs the same command and resumes the same run;
# when the command finishes, the tasks still waiting are cancelled.
#SBATCH -p gpu
#SBATCH -A cs7980.202710
#SBATCH --gres=gpu:h200:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -J elm_job
#SBATCH -o /home/%u/elm_logs/%x_%j.log
set -eo pipefail
if [ $# -eq 0 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi
stop() { echo "job.sh: STOP: $*" >&2; exit 1; }
ELM_PROJECT=${ELM_PROJECT:-$HOME/Enhancing_LLM_Memory}
cd "$ELM_PROJECT"
source scripts/cluster/env.sh
export HF_HUB_OFFLINE=1          # a job never downloads: a missing model stops at once (download_models.sh)
echo "job ${SLURM_JOB_ID:-none} (array ${SLURM_ARRAY_JOB_ID:-none}, task ${SLURM_ARRAY_TASK_ID:-none}) on $(hostname), $(date)"
echo "python: $(command -v python) | run date: ${ELM_RUN_DATE:-today} | code: ${ELM_COMMIT:-?} | command: python $*"

[ -x "$ELM_ENV/bin/python" ] || stop "no environment at $ELM_ENV: sbatch scripts/cluster/setup_env.sh (docs/cluster.md b)"
[ "$(command -v python)" = "$ELM_ENV/bin/python" ] || stop "python is $(command -v python), expected $ELM_ENV/bin/python"
[ -n "${ELM_COMMIT:-}" ] || stop "ELM_COMMIT is not set: submit jobs with scripts/cluster/submit.sh"
git cat-file -e "${ELM_COMMIT}^{commit}" 2>/dev/null || stop "commit $ELM_COMMIT is not in this clone"
git diff --quiet "$ELM_COMMIT" HEAD -- . ':(exclude)data' \
  || stop "the code in $ELM_PROJECT is no longer that of commit ${ELM_COMMIT:0:7}, which this job was submitted from (new code was pulled while it waited): submit it again"
CHANGED=$(git status --porcelain --untracked-files=all -- . ':(exclude)data')
[ -z "$CHANGED" ] || stop "code files differ from the commit in the clone (code is changed on the laptop and pulled): $CHANGED"
export ELM_JOB_RUNS="$ELM_LOGS/runs_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}.txt"   # filled by runs.write_run_card
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python "$@"

if [ -n "${SLURM_ARRAY_JOB_ID:-}" ]; then
  echo "the run is finished: cancelling the waiting tasks of array ${SLURM_ARRAY_JOB_ID}"
  scancel --state=PENDING "${SLURM_ARRAY_JOB_ID}" || true
fi
timeout 600 python scripts/cluster/push_results.py --job --label "${SLURM_JOB_NAME:-job} ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-}}" \
  || echo "job.sh: the results are not on GitHub yet (above). They are safe in $ELM_PROJECT; the next submit.sh (or push_results.py --sync on a login node) pushes them."
echo "done $(date)"
