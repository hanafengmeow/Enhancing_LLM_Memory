#!/bin/bash
# Submit a GPU job on Explorer (run it on a login node, from the clone ~/Enhancing_LLM_Memory):
#   scripts/cluster/submit.sh [--hours H] [--chain N] [--name NAME] [--mail] [--no-sync] [--dry-run] <script.py> [args]
#
#   --hours H    time limit of each job, whole hours (default 8, the maximum of partition gpu)
#   --chain N    a serial job array of N tasks (--array=1-N%1): each task starts when the one
#                before ends and resumes the same run; waiting tasks are cancelled once it is done
#   --name NAME  job name and log name (default: <stage>_<script>, e.g. filter_run_local)
#   --mail       e-mail to $USER@northeastern.edu when the job ends or fails
#   --no-sync    do not bring the clone up to date first: for a job next to one that is queued or
#                running, from the same code (a sync then would change the code under that job)
#   --dry-run    print the sbatch command instead of submitting it (no sync)
#
# First the clone is brought up to date (push_results.py --sync: results not on GitHub yet are committed and
# pushed, the laptop's new commits are pulled). The job then runs exactly that code: the last commit that changed
# code goes to the job as ELM_COMMIT, and job.sh stops if the clone's code changed before it started. <script.py> is relative
# to the project root, e.g. scripts/filter/run_local.py. Every job runs on partition gpu with one H200, under
# the account $ELM_ACCOUNT (env.sh). All tasks share the submission date as their run date, so they write into
# the same run folder. Logs: ~/elm_logs/<name>_<jobid>.log (job arrays: <name>_<arrayid>_<task>.log).
set -eo pipefail
usage() { sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; }

HOURS=8; CHAIN=1; NAME=""; MAIL=0; DRY=0; SYNC=1
while [ $# -gt 0 ]; do
  case "$1" in
    --hours) HOURS="$2"; shift 2 ;;
    --chain) CHAIN="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --mail) MAIL=1; shift ;;
    --no-sync) SYNC=0; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --*) echo "submit.sh: unknown option $1" >&2; usage >&2; exit 2 ;;
    *) break ;;
  esac
done
[ $# -ge 1 ] || { usage >&2; exit 2; }
SCRIPT="$1"; shift
[[ "$HOURS" =~ ^[0-9]+$ ]] && [ "$HOURS" -ge 1 ] || { echo "submit.sh: --hours needs whole hours, got $HOURS" >&2; exit 2; }
[[ "$CHAIN" =~ ^[0-9]+$ ]] && [ "$CHAIN" -ge 1 ] || { echo "submit.sh: --chain needs a number >= 1, got $CHAIN" >&2; exit 2; }
[ "$HOURS" -le 8 ] || echo "submit.sh: WARNING: partition gpu allows at most 8 hours per job" >&2

PROJECT="$(cd "$(dirname "$0")/../.." && pwd)"
[ -f "$PROJECT/$SCRIPT" ] || { echo "submit.sh: no such script in the project: $SCRIPT" >&2; exit 2; }
export ELM_PROJECT="$PROJECT"
source "$PROJECT/scripts/cluster/env.sh"
mkdir -p "$ELM_LOGS"
[ -n "$NAME" ] || NAME=$(echo "$SCRIPT" | sed -E 's#^(\./)?scripts/##; s#\.py$##; s#/#_#g')

if [ "$DRY" = 0 ] && [ "$SYNC" = 1 ]; then
  python "$PROJECT/scripts/cluster/push_results.py" --sync \
    || { echo "submit.sh: the clone could not be brought up to date (above); nothing was submitted." >&2; exit 1; }
fi
CHANGED=$(git -C "$PROJECT" status --porcelain --untracked-files=all -- . ':(exclude)data')
[ -z "$CHANGED" ] || { echo "submit.sh: code files in $PROJECT differ from its commit (code is changed on the laptop and pulled): $CHANGED" >&2; exit 1; }
COMMIT=$(git -C "$PROJECT" log -1 --format=%H -- . ':(exclude)data')   # the last code commit: on GitHub, never rebased

ARGS=(--partition=gpu --gres=gpu:h200:1 --time="$HOURS:00:00" --job-name="$NAME" --account="$ELM_ACCOUNT"
      --chdir="$PROJECT" --export="ALL,ELM_PROJECT=$PROJECT,ELM_RUN_DATE=$(date +%F),ELM_COMMIT=$COMMIT")
if [ "$CHAIN" -gt 1 ]; then
  ARGS+=(--array="1-$CHAIN%1" --output="$ELM_LOGS/%x_%A_%a.log")
else
  ARGS+=(--output="$ELM_LOGS/%x_%j.log")
fi
[ "$MAIL" = 0 ] || ARGS+=(--mail-type=END,FAIL --mail-user="$USER@northeastern.edu")

CMD=(sbatch "${ARGS[@]}" "$PROJECT/scripts/cluster/job.sh" "$SCRIPT" "$@")
if [ "$DRY" = 1 ]; then
  printf '%q ' "${CMD[@]}"; echo
else
  "${CMD[@]}"
  echo "code: ${COMMIT:0:7} | log: $ELM_LOGS/${NAME}_<jobid>.log | results reach GitHub at the end of the job or with the next submit.sh"
fi
