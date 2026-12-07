#!/bin/bash
# Publish the clone's results from a CPU job (run it on a login node, from the clone ~/Enhancing_LLM_Memory):
#   scripts/cluster/sync.sh [--platform P] [--dry-run]
#
# A login node never runs our Python (user, 2026-10-15: the login node killed push_results.py --sync three times),
# so the Python publish, python scripts/cluster/push_results.py --sync, runs here as a batch job on partition short
# (no GPU; 30 minutes, 2 CPUs, 8 GB): it commits every complete run folder not committed yet, rebuilds data/INDEX.md,
# rebases onto GitHub's main and pushes. Needed when submit.sh refuses (complete runs not committed, or both the
# clone and GitHub have new commits) and when a job's end says "NOT pushed". Log: ~/elm_logs/sync_<jobid>.log; its
# last lines say what was committed and whether it is on GitHub. Jobs may be queued or running meanwhile (a run they
# are still writing is not complete, so it is not committed). Each registered experiment's complete runs (experiments.txt)
# are committed first, by core/scripts/push_results.py --experiment <name> --commit (its own <name>/data/ only: no
# fetch, rebase or push); CAA's sync then commits CAA's runs and data/INDEX.md and does the one fetch, the one rebase of
# every commit and the one push. So neither publish ever meets the other's uncommitted files (CAA's sync refuses
# tracked changes outside its own results). --platform P: the cluster's file scripts/cluster/platforms/P.sh (default
# explorer; on NCSA Delta: delta, where the job runs on one A40 and is checked against the allocation's balance).
# --dry-run prints the sbatch command.
set -eo pipefail
usage() { sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; }
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --platform) [ -n "${2:-}" ] || { echo "sync.sh: --platform needs a name" >&2; exit 2; }; export ELM_PLATFORM="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "sync.sh: unknown option $1" >&2; usage >&2; exit 2 ;;
  esac
done
PROJECT="$(cd "$(dirname "$0")/../.." && pwd)"
export ELM_PROJECT="$PROJECT"
source "$PROJECT/scripts/cluster/env.sh"
mkdir -p "$ELM_LOGS" "$ELM_JOBS"
elm_check_budget cpu 1 1 || exit 2     # the platform's hour budget (Delta; Explorer has none): 30 minutes, counted as 1 h
# --chdir is the snapshots' folder, not the clone: a job whose working folder is the clone would count as a job of
# the old kind that runs the clone's code, and the sync would refuse itself (common/git/publish.py our_jobs).
# the experiments first (each only commits), then CAA's sync (the one rebase and push); a failed step stops the rest (&&).
# shared_core and the experiment come from the clone's core/src and <name>/src (the environment need not install them).
# a clone that holds none of CAA's runs keeps data/INDEX.md as committed (the platform's ELM_CAA_INDEX; AICR: keep)
KEEP_INDEX=""; [ "${ELM_CAA_INDEX:-rebuild}" != keep ] || KEEP_INDEX=" --keep-index"
STEPS=""
for e in $ELM_EXPERIMENTS; do STEPS+="PYTHONPATH=core/src:$e/src python core/scripts/push_results.py --experiment $e --commit && "; done
CMD=(sbatch --partition="$ELM_CPU_PARTITION" $ELM_CPU_ARGS --account="$ELM_ACCOUNT" --time=00:30:00 --cpus-per-task=2 --mem=8G --job-name=elm_sync
     --chdir="$ELM_JOBS" --output="$ELM_LOGS/sync_%j.log" --export="ALL,ELM_PROJECT=$PROJECT"
     --wrap "cd \"$PROJECT\" && source scripts/cluster/env.sh && ${STEPS}python scripts/cluster/push_results.py --sync$KEEP_INDEX")
if [ "$DRY" = 1 ]; then
  shown=$(printf '%q ' "${CMD[@]}"); echo "${shown% }"
  exit 0
fi
OUT=$("${CMD[@]}") || { echo "sync.sh: sbatch failed (above)" >&2; exit 1; }
echo "$OUT"
JOB_ID=$(echo "$OUT" | sed -nE 's/.*Submitted batch job ([0-9]+).*/\1/p')
echo "log: $ELM_LOGS/sync_${JOB_ID:-<jobid>}.log (its last lines say what was committed and whether it is on GitHub); then submit.sh goes ahead"
