#!/bin/bash
# Submit a GPU job on Explorer (run it on a login node, from the clone ~/Enhancing_LLM_Memory):
#   scripts/cluster/submit.sh [--hours H] [--chain N | --shards N] [--gpu h200|a100] [--name NAME] [--mail] [--no-sync] [--dry-run] <script.py> [args]
#
#   --hours H    time limit of each job, whole hours from 1 to 8 (default 8, the maximum of partition gpu)
#   --chain N    a serial job array of N tasks (--array=1-N%1): each task starts when the one
#                before ends and resumes the same run; waiting tasks are cancelled once the run is
#                complete, or when a task fails with an error (job.sh)
#   --shards N   N separate GPU jobs that run AT THE SAME TIME, each the same command with --shard K/N (shard K of N:
#                papers K, K+N, ... into its own run folder <tag>.shard<K>of<N>; common/shards.py), plus one CPU job
#                on partition short that waits for all N (afterok) and runs the same command with --merge-shards N
#                from the same commit: it merges the shard folders into the run <date>_<model>_<tag> and publishes
#                it. Only the stages whose papers are independent take --shard (filter's measure path, gap, steer);
#                --shards with --chain is refused. Logs: <name>_shard<K>_<jobid>.log and <name>_merge_<jobid>.log
#   --gpu G      h200 (default: --gres=gpu:h200:1, 143 GB) or a100 (--gres=gpu:a100:1 --constraint=a100@80g:
#                an A100 with 80 GB, which Qwen3-32B also fits); the job log names it
#   --name NAME  job name and log name (default: <stage>_<script>, e.g. filter_run_local)
#   --mail       e-mail to $USER@northeastern.edu when the job ends or fails
#   --no-sync    do not bring the clone up to date first: the job runs the clone's current commit (needed while
#                a job of the old kind, which runs the clone's own code, is queued or running: the sync refuses)
#   --dry-run    print the sbatch command(s) instead of submitting (no sync)
#
# First the clone is brought up to date (push_results.py --sync: results not on GitHub yet are committed and
# pushed, the laptop's new commits are pulled; when only the push fails, the code is still GitHub's and the job is
# submitted, and the next sync pushes the results). The job then runs exactly the clone's commit at this moment
# (ELM_HEAD; its last code commit is ELM_COMMIT): job.sh makes a snapshot of it, ~/elm_jobs/<job id> (a git
# worktree without data/), runs python there and writes the results into this clone's data/, so later pulls
# never change a queued or running job. <script.py> is relative to the project root, e.g.
# scripts/filter/run_local.py. Every job runs on partition gpu under the account $ELM_ACCOUNT (env.sh). All tasks
# share the submission date as their run date, so they write into the same run folder. Logs:
# ~/elm_logs/<name>_<jobid>.log (job arrays: <name>_<arrayid>_<task>.log).
set -eo pipefail
usage() { sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'; }

HOURS=8; CHAIN=1; SHARDS=0; GPU=h200; NAME=""; MAIL=0; DRY=0; SYNC=1
while [ $# -gt 0 ]; do
  case "$1" in
    --hours) HOURS="$2"; shift 2 ;;
    --chain) CHAIN="$2"; shift 2 ;;
    --shards) SHARDS="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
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
[[ "$SHARDS" =~ ^[0-9]+$ ]] && { [ "$SHARDS" -eq 0 ] || [ "$SHARDS" -ge 2 ]; } || { echo "submit.sh: --shards needs a number >= 2, got $SHARDS" >&2; exit 2; }
[ "$SHARDS" -eq 0 ] || [ "$CHAIN" -eq 1 ] || { echo "submit.sh: --shards and --chain do not go together: the shards run at the same time, each in one job; a shard that needs more than 8 hours is split into more shards" >&2; exit 2; }
# Over 8 hours Slurm accepts the job but keeps it pending for ever on partition gpu: refuse it here.
[ "$HOURS" -le 8 ] || { echo "submit.sh: --hours $HOURS: partition gpu allows at most 8 hours per job; use --chain N for longer work" >&2; exit 2; }
case "$GPU" in
  h200) GPU_ARGS=(--gres=gpu:h200:1) ;;
  a100) GPU_ARGS=(--gres=gpu:a100:1 --constraint=a100@80g) ;;   # the 80 GB A100 only: the 40 GB one cannot hold Qwen3-32B
  *) echo "submit.sh: --gpu must be h200 or a100, got $GPU" >&2; exit 2 ;;
esac
for arg in "$@"; do
  case "$arg" in
    --shard|--shard=*|--merge-shards|--merge-shards=*)
      [ "$SHARDS" -eq 0 ] || { echo "submit.sh: --shards N adds --shard K/N and --merge-shards N itself: leave them out of the script's arguments" >&2; exit 2; } ;;
  esac
done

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
HEAD_COMMIT=$(git -C "$PROJECT" rev-parse HEAD)   # what the job's snapshot holds: this code, and the docs as they are now
mkdir -p "$ELM_JOBS"

# The job works in $ELM_JOBS, not in the clone (squeue's working folder): a sync then knows it is not a job of the
# old kind that runs the clone's own code (common/git/publish.py our_jobs).
RUN_DATE=$(date +%F)
EXPORT="ALL,ELM_PROJECT=$PROJECT,ELM_JOBS=$ELM_JOBS,ELM_RUN_DATE=$RUN_DATE,ELM_COMMIT=$COMMIT,ELM_HEAD=$HEAD_COMMIT"
COMMON=(--job-name="$NAME" --account="$ELM_ACCOUNT" --chdir="$ELM_JOBS")
[ "$MAIL" = 0 ] || COMMON+=(--mail-type=END,FAIL --mail-user="$USER@northeastern.edu")
GPU_JOB=(--partition=gpu "${GPU_ARGS[@]}" --time="$HOURS:00:00" "${COMMON[@]}" --export="$EXPORT,ELM_GPU=$GPU")

# submit CMD...: run it, or print it with --dry-run; the job id Slurm answers goes to JOB_ID ("dry" without one).
submit() {
  if [ "$DRY" = 1 ]; then
    local shown
    shown=$(printf '%q ' "$@")
    echo "${shown% }"
    JOB_ID=dry
  else
    OUT=$("$@") || { echo "submit.sh: sbatch failed (above)" >&2; exit 1; }
    echo "$OUT"
    JOB_ID=$(echo "$OUT" | sed -nE 's/.*Submitted batch job ([0-9]+).*/\1/p')
    [ -n "$JOB_ID" ] || { echo "submit.sh: sbatch gave no job id: $OUT" >&2; exit 1; }
  fi
}

if [ "$SHARDS" -ge 2 ]; then
  # N GPU jobs at once (no dependency between them), then the merge: a CPU job on partition short that starts only
  # when every shard ended well (afterok; a failed shard leaves it pending with an unsatisfiable dependency, which
  # --kill-on-invalid-dep removes). It runs the same code snapshot commit and publishes the merged run.
  IDS=()
  for K in $(seq 1 "$SHARDS"); do
    submit sbatch "${GPU_JOB[@]}" --output="$ELM_LOGS/${NAME}_shard${K}_%j.log" "$PROJECT/scripts/cluster/job.sh" "$SCRIPT" "$@" --shard "$K/$SHARDS"
    IDS+=("$JOB_ID")
  done
  DEP=$(IFS=:; echo "afterok:${IDS[*]}")
  submit sbatch --partition=short --time=02:00:00 --cpus-per-task=2 --mem=16G "${COMMON[@]}" --export="$EXPORT,ELM_GPU=none" \
    --dependency="$DEP" --kill-on-invalid-dep=yes --output="$ELM_LOGS/${NAME}_merge_%j.log" \
    "$PROJECT/scripts/cluster/job.sh" "$SCRIPT" "$@" --merge-shards "$SHARDS"
  [ "$DRY" = 1 ] || echo "code: ${COMMIT:0:7} (snapshot of ${HEAD_COMMIT:0:7} in $ELM_JOBS/<jobid>) | gpu: $GPU | shards: ${IDS[*]} (logs $ELM_LOGS/${NAME}_shard<K>_<jobid>.log) | merge: $JOB_ID after all of them ($ELM_LOGS/${NAME}_merge_$JOB_ID.log) | results reach GitHub at the end of each job or with the next submit.sh"
  exit 0
fi

ARGS=("${GPU_JOB[@]}")
if [ "$CHAIN" -gt 1 ]; then
  ARGS+=(--array="1-$CHAIN%1" --output="$ELM_LOGS/%x_%A_%a.log")
else
  ARGS+=(--output="$ELM_LOGS/%x_%j.log")
fi
submit sbatch "${ARGS[@]}" "$PROJECT/scripts/cluster/job.sh" "$SCRIPT" "$@"
[ "$DRY" = 1 ] || echo "code: ${COMMIT:0:7} (snapshot of ${HEAD_COMMIT:0:7} in $ELM_JOBS/<jobid>) | gpu: $GPU | log: $ELM_LOGS/${NAME}_<jobid>.log | results reach GitHub at the end of the job or with the next submit.sh"
