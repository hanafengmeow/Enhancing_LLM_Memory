#!/bin/bash
# The body of every GPU job; submit it with scripts/cluster/submit.sh (name, time, chain, account):
#   sbatch scripts/cluster/job.sh <script.py> [args]
# Enters the environment, goes to the project root on scratch, runs `python <script.py> [args]`.
# In a job array (submit.sh --chain N) every task runs the same command and resumes the same run;
# when the command finishes, the tasks still waiting are cancelled.
#SBATCH -p gpu
#SBATCH -A cs7980.202710
#SBATCH --gres=gpu:h200:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -J elm_job
#SBATCH -o /scratch/feng.yi3/logs/%x_%j.log
set -eo pipefail
if [ $# -eq 0 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi
ELM_PROJECT=${ELM_PROJECT:-/scratch/feng.yi3/Enhancing_LLM_Memory}
cd "$ELM_PROJECT"
source scripts/cluster/env.sh
echo "job ${SLURM_JOB_ID:-none} (array ${SLURM_ARRAY_JOB_ID:-none}, task ${SLURM_ARRAY_TASK_ID:-none}) on $(hostname), $(date)"
echo "python: $(command -v python) | run date: ${ELM_RUN_DATE:-today} | command: python $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python "$@"

if [ -n "${SLURM_ARRAY_JOB_ID:-}" ]; then
  echo "the run is finished: cancelling the waiting tasks of array ${SLURM_ARRAY_JOB_ID}"
  scancel --state=PENDING "${SLURM_ARRAY_JOB_ID}" || true
fi
echo "done $(date)"
