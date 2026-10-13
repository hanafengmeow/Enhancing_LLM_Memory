#!/bin/bash
# Submit a GPU job on Explorer (run it on a login node):
#   scripts/cluster/submit.sh [--hours H] [--chain N] [--name NAME] [--mail] [--dry-run] <script.py> [args]
#
#   --hours H    time limit of each job, whole hours (default 8, the maximum of partition gpu)
#   --chain N    a serial job array of N tasks (--array=1-N%1): each task starts when the one
#                before ends and resumes the same run; waiting tasks are cancelled once it is done
#   --name NAME  job name and log name (default: <stage>_<script>, e.g. filter_run_local)
#   --mail       e-mail to $USER@northeastern.edu when the job ends or fails
#   --dry-run    print the sbatch command instead of submitting it
#
# <script.py> is relative to the project root, e.g. scripts/filter/run_local.py. Every job runs on
# partition gpu with one H200, under the account $ELM_ACCOUNT (scripts/cluster/env.sh). All tasks
# share the submission date as their run date, so they write into the same run folder.
# Logs: /scratch/feng.yi3/logs/<name>_<jobid>.log (job arrays: <name>_<arrayid>_<task>.log).
set -eo pipefail
usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; }

HOURS=8; CHAIN=1; NAME=""; MAIL=0; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --hours) HOURS="$2"; shift 2 ;;
    --chain) CHAIN="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --mail) MAIL=1; shift ;;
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
source "$PROJECT/scripts/cluster/env.sh"
[ -n "$NAME" ] || NAME=$(echo "$SCRIPT" | sed -E 's#^(\./)?scripts/##; s#\.py$##; s#/#_#g')

ARGS=(--partition=gpu --gres=gpu:h200:1 --time="$HOURS:00:00" --job-name="$NAME" --account="$ELM_ACCOUNT"
      --chdir="$PROJECT" --export="ALL,ELM_PROJECT=$PROJECT,ELM_RUN_DATE=$(date +%F)")
if [ "$CHAIN" -gt 1 ]; then
  ARGS+=(--array="1-$CHAIN%1" --output="/scratch/feng.yi3/logs/%x_%A_%a.log")
else
  ARGS+=(--output="/scratch/feng.yi3/logs/%x_%j.log")
fi
[ "$MAIL" = 0 ] || ARGS+=(--mail-type=END,FAIL --mail-user="$USER@northeastern.edu")

CMD=(sbatch "${ARGS[@]}" "$PROJECT/scripts/cluster/job.sh" "$SCRIPT" "$@")
if [ "$DRY" = 1 ]; then
  printf '%q ' "${CMD[@]}"; echo
else
  "${CMD[@]}"
fi
