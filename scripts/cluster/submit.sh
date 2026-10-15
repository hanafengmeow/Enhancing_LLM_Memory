#!/bin/bash
# Submit a GPU job on Explorer (run it on a login node, from the clone ~/Enhancing_LLM_Memory):
#   scripts/cluster/submit.sh [--hours H] [--chain N] [--name NAME] [--mail] [--no-sync] [--dry-run] <script.py> [args]
#
#   --hours H    time limit of each job, whole hours from 1 to 8 (default 8, the maximum of partition gpu)
#   --chain N    a serial job array of N tasks (--array=1-N%1): each task starts when the one
#                before ends and resumes the same run; waiting tasks are cancelled once the run is
#                complete, or when a task fails with an error (job.sh)
#   --name NAME  job name and log name (default: <stage>_<script>, e.g. filter_run_local)
#   --mail       e-mail to $USER@northeastern.edu when the job ends or fails
#   --no-sync    do not bring the clone up to date first: for a job next to one that is queued or
#                running, from the same code (a sync then would change the code under that job)
#   --dry-run    print the sbatch command instead of submitting it (no sync)
#
# First the clone is brought up to date (push_results.py --sync: results not on GitHub yet are committed and
# pushed, the laptop's new commits are pulled; when only the push fails, the code is still GitHub's and the job is
# submitted, and the next sync pushes the results). The job then runs exactly that code: the last commit that changed
# code goes to the job as ELM_COMMIT, and job.sh stops if the clone's code changed before it started. <script.py> is relative
# to the project root, e.g. scripts/filter/run_local.py. Every job runs on partition gpu with one H200, under
# the account $ELM_ACCOUNT (env.sh). All tasks share the submission date as their run date, so they write into
# the same run folder. Logs: ~/elm_logs/<name>_<jobid>.log (job arrays: <name>_<arrayid>_<task>.log).
set -eo pipefail
usage() { sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; }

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
# Over 8 hours Slurm accepts the job but keeps it pending for ever on partition gpu, and a pending job of ours
# blocks every later sync (push_results.py --sync refuses while one is queued): refuse it here.
[ "$HOURS" -le 8 ] || { echo "submit.sh: --hours $HOURS: partition gpu allows at most 8 hours per job; use --chain N for longer work" >&2; exit 2; }

PROJECT="$(cd "$(dirname "$0")/../.." && pwd)"
[ -f "$PROJECT/$SCRIPT" ] || { echo "submit.sh: no such script in the project: $SCRIPT" >&2; exit 2; }
export ELM_PROJECT="$PROJECT"
source "$PROJECT/scripts/cluster/env.sh"
mkdir -p "$ELM_LOGS"
[ -n "$NAME" ] || NAME=$(echo "$SCRIPT" | sed -E 's#^(\./)?scripts/##; s#\.py$##; s#/#_#g')

if [ "$DRY" = 0 ] && [ "$SYNC" = 1 ]; then
  # Exit 3 (NOT_PUSHED): the fetch and the rebase worked and only the push failed, so the clone holds GitHub's
  # code and the job may run it; the results wait in the clone for the next sync. Anything else: stop.
  SYNC_RC=0
  python "$PROJECT/scripts/cluster/push_results.py" --sync || SYNC_RC=$?
  case "$SYNC_RC" in
    0) ;;
    3) echo "submit.sh: the results are not on GitHub yet (above), but the clone has GitHub's code: submitting; the next sync pushes them" >&2 ;;
    *) echo "submit.sh: the clone could not be brought up to date (above); nothing was submitted." >&2; exit 1 ;;
  esac
fi
CHANGED=$(git -C "$PROJECT" status --porcelain --untracked-files=all -- $ELM_CODE_PATHS | grep -v '/\.nfs[0-9a-f]*$' || true)   # .nfs* = a file NFS keeps after a delete, not code
[ -z "$CHANGED" ] || { echo "submit.sh: code files in $PROJECT differ from its commit (code is changed on the laptop and pulled): $CHANGED" >&2; exit 1; }
COMMIT=$(git -C "$PROJECT" log -1 --format=%H -- $ELM_CODE_PATHS)   # the last code commit: on GitHub, never rebased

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
