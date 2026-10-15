#!/bin/bash
# The body of every GPU job; submit it with scripts/cluster/submit.sh (name, time, chain, account):
#   sbatch scripts/cluster/job.sh <script.py> [args]
# Checks the clone first: its code must be that of the commit submit.sh recorded ($ELM_COMMIT), with no local
# code changes, and python must import elm from this clone. Enters the environment, runs `python <script.py> [args]`,
# then commits the complete run folders it wrote and pushes them if that is a fast-forward (push_results.py --job;
# otherwise the next sync does), and ends with a read-only check that this node reaches GitHub.
# In a job array (submit.sh --chain N) every task runs the same command and resumes the same run; the waiting
# tasks are cancelled when the command ends and every run of the chain is complete, or when it fails with an error.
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
  sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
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
# --export=ALL brings the login shell's variables into the job. env.sh unsets PYTHONPATH and the model cache
# variables; this checks that python really imports elm from this clone (not an old clone, not a copy on a path)
# and shows which model cache it reads.
ELM_SRC=$(cd "$ELM_PROJECT/src" && pwd -P) || stop "no src folder in $ELM_PROJECT"
ELM_FILE=$(python -c 'import os, elm; print(os.path.realpath(elm.__file__))' 2>&1) \
  || stop "python cannot import elm: $ELM_FILE (sbatch scripts/cluster/setup_env.sh installs this clone, docs/cluster.md b)"
case "$ELM_FILE" in
  "$ELM_SRC"/*) ;;
  *) stop "python imports elm from $ELM_FILE, not from $ELM_SRC: another copy of the code comes first (sbatch scripts/cluster/setup_env.sh installs this clone, docs/cluster.md b)" ;;
esac
HUB_CACHE=$(python -c 'from huggingface_hub import constants; print(constants.HF_HUB_CACHE)' 2>&1) || HUB_CACHE="unknown: $HUB_CACHE"
echo "elm: $ELM_FILE | model cache: $HUB_CACHE"
[ -n "${ELM_COMMIT:-}" ] || stop "ELM_COMMIT is not set: submit jobs with scripts/cluster/submit.sh"
git cat-file -e "${ELM_COMMIT}^{commit}" 2>/dev/null || stop "commit $ELM_COMMIT is not in this clone"
git diff --quiet "$ELM_COMMIT" HEAD -- $ELM_CODE_PATHS \
  || stop "the code in $ELM_PROJECT is no longer that of commit ${ELM_COMMIT:0:7}, which this job was submitted from (new code was pulled while it waited): submit it again"
CHANGED=$(git status --porcelain --untracked-files=all -- $ELM_CODE_PATHS | grep -v '/\.nfs[0-9a-f]*$' || true)   # .nfs* = a file NFS keeps after a delete, not code
[ -z "$CHANGED" ] || stop "code files differ from the commit in the clone (code is changed on the laptop and pulled): $CHANGED"
export ELM_JOB_RUNS="$ELM_LOGS/runs_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}.txt"   # filled by runs.write_run_card
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# The command's exit status decides what happens to the tasks still waiting in a chain (submit.sh --chain):
#   0        it ended normally. If every run the chain wrote is complete (run.json status), nothing is left to
#            resume: the waiting tasks are cancelled. If one ended partial or started, they continue it.
#   143/137  python was killed (SIGTERM or SIGKILL: the time limit, scancel, the memory limit): the next task
#            resumes the run, so nothing is cancelled.
#   other    a Python error (a refused run, a missing file, a bug): every waiting task would load the model and
#            fail the same way, so they are cancelled; the job still publishes, then ends with that status.
cancel_waiting() {
  [ -n "${SLURM_ARRAY_JOB_ID:-}" ] || return 0
  echo "job.sh: $1: cancelling the waiting tasks of array $SLURM_ARRAY_JOB_ID"
  scancel --state=PENDING "$SLURM_ARRAY_JOB_ID" || true
}
set +e
python "$@"
RC=$?
set -e
case "$RC" in
  0)
    UNFINISHED=$(python scripts/cluster/push_results.py --unfinished) \
      || UNFINISHED="(the list of the runs this job wrote could not be read, above)"
    if [ -z "$UNFINISHED" ]; then
      cancel_waiting "the command finished and every run it wrote is complete"
    else
      echo "job.sh: not complete (a waiting task of a chain continues it): $UNFINISHED"
    fi ;;
  137|143)
    echo "job.sh: python was killed (exit $RC: the time limit, scancel or the memory limit); a waiting task of a chain resumes the run" ;;
  *)
    echo "job.sh: python failed with exit status $RC (above)" >&2
    cancel_waiting "every waiting task would fail the same way" ;;
esac

timeout 600 python scripts/cluster/push_results.py --job --label "${SLURM_JOB_NAME:-job} ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-}}" \
  || echo "job.sh: the results are not on GitHub yet (above). They are safe in $ELM_PROJECT; the next submit.sh (or push_results.py --sync on a login node) pushes them."
# Whether this node reaches GitHub, also for a job that wrote no run (it pushes nothing, so the lines above
# cannot show it): a read-only query of the remote's branches.
if REMOTE_OUT=$(timeout 60 git ls-remote --heads origin 2>&1); then
  echo "GitHub: reachable from $(hostname) (git ls-remote origin)"
else
  echo "GitHub: NOT reachable from $(hostname) (git ls-remote origin): $(printf '%s\n' "$REMOTE_OUT" | tail -n 1)"
fi
echo "done $(date)"
exit "$RC"
