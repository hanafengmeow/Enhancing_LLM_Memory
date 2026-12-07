#!/bin/bash
# The body of every GPU job; submit it with scripts/cluster/submit.sh (name, time, GPU, chain, account):
#   sbatch scripts/cluster/job.sh <script.py> [args]
# Runs the code of the commit submit.sh recorded, from the job's own snapshot: a git worktree of the clone at
# $ELM_HEAD, without data/, in ~/elm_jobs/<job id> (made by the first task, reused by the later tasks of a chain).
# python imports elm from the snapshot (PYTHONPATH) and writes every result into the clone's data/
# (ELM_DATA_ROOT), so a pull into the clone while the job waits or runs changes nothing under it. An experiment's job
# (ELM_EXPERIMENT=<name>, set by submit.sh for a script in a registered folder) imports shared_core and <name> from the
# snapshot and writes into the clone's <name>/data/ (CORE_DATA_ROOT); core/scripts/ publishes its runs. Then commits
# the complete run folders it wrote and pushes them if that is a fast-forward (push_results.py --job; otherwise
# the next sync does), ends with a read-only check that this node reaches GitHub, and removes the snapshot when
# the job (or its chain) ended well; a failed job keeps it for a look (docs/cluster_explorer.md f says how to remove it).
# In a job array (submit.sh --chain N) every task runs the same command and resumes the same run; the waiting
# tasks are cancelled when the command ends and every run of the chain is complete, or when it fails with an error.
# The partition, the GPU (--gres) and the time come from submit.sh's sbatch options: the merge job of a sharded
# run (submit.sh --shards N) runs this same file on partition short without a GPU. A packed shard job (submit.sh
# --shards N --pack, ELM_PACK=N) runs the command N times at once in this one job, with --shard K/N on its K-th GPU
# (with --only-shards: its listed shards K of N, ELM_PACK_SHARDS and ELM_PACK_OF, the k-th on its k-th GPU), and decides
# the chain and the publish once from the exit statuses (run_pack below).
# A task on HyperQueue's list (submit.sh --hq, ELM_JOB_KEY) runs this same file inside a worker's allocation: its
# snapshot, its list of runs and its log are named by the key submit.sh made, not by the Slurm job (one allocation
# runs many tasks, and a task cut by its worker's time limit starts again in another allocation and resumes the run
# from the same snapshot); no chain exists there, and the backup runs here, at the end of the task (ELM_BACKUP).
#SBATCH -p gpu
#SBATCH -A cs7980.202710
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -J elm_job
#SBATCH -o /home/%u/elm_logs/%x_%j.log
set -eo pipefail
if [ $# -eq 0 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi
stop() { echo "job.sh: STOP: $*" >&2; exit 1; }
# Slurm runs the copy of this file it stored at submission; everything else it reads comes from the snapshot, so
# up to the snapshot only the variables submit.sh exported are used.
ELM_PROJECT=${ELM_PROJECT:-$HOME/Enhancing_LLM_Memory}
if [ -n "${ELM_JOB_KEY:-}" ]; then
  exec 2>&1                # hq keeps a task's stdout and stderr apart: one log, as sbatch --output gives
  # the Slurm job here is the worker's allocation, hq's own: never a chain of ours, whatever it was submitted as
  unset SLURM_ARRAY_JOB_ID SLURM_ARRAY_TASK_ID SLURM_ARRAY_TASK_MAX
  echo "hq task $ELM_JOB_KEY (hq job ${HQ_JOB_ID:-none}, start ${HQ_INSTANCE_ID:-none}) in the worker's allocation ${SLURM_JOB_ID:-none}"
fi
# What names the snapshot and the list of runs: the Slurm job (a chain: its array), or the hq task's key.
JOB_KEY=${ELM_JOB_KEY:-${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}}
echo "job ${SLURM_JOB_ID:-none} (array ${SLURM_ARRAY_JOB_ID:-none}, task ${SLURM_ARRAY_TASK_ID:-none}) on $(hostname), $(date)"
for v in ELM_COMMIT ELM_HEAD ELM_JOBS; do
  [ -n "${!v:-}" ] || stop "$v is not set: submit jobs with scripts/cluster/submit.sh"
done
git -C "$ELM_PROJECT" cat-file -e "${ELM_HEAD}^{commit}" 2>/dev/null || stop "commit $ELM_HEAD is not in $ELM_PROJECT"
# A packed shard job needs its N GPUs before anything starts: the GPUs Slurm gave the job (CUDA_VISIBLE_DEVICES,
# 0,...,N-1 when the job is confined to its cards; else nvidia-smi's list). The k-th GPU runs the k-th of its shards
# (1..N, or ELM_PACK_SHARDS of ELM_PACK_OF: submit.sh --pack --only-shards). Fewer than N: STOP
# (no snapshot made, nothing run or cancelled; each waiting task of a chain stops the same way within seconds).
PACK=${ELM_PACK:-}; GPUS=()
if [ -n "$PACK" ]; then
  [[ "$PACK" =~ ^[0-9]+$ ]] && [ "$PACK" -ge 2 ] || stop "ELM_PACK=$PACK: a packed job runs N >= 2 shards (submit.sh --shards N --pack)"
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=, read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
  else
    GPUS=($(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || true))
  fi
  # its shards: K of N for each GPU (submit.sh --only-shards with --pack: ELM_PACK_SHARDS K:K:..., ELM_PACK_OF N); else 1..N of N
  PACK_OF=${ELM_PACK_OF:-$PACK}
  if [ -n "${ELM_PACK_SHARDS:-}" ]; then IFS=: read -r -a PACK_SHARDS <<< "$ELM_PACK_SHARDS"; else PACK_SHARDS=($(seq 1 "$PACK")); fi
  [ "${#PACK_SHARDS[@]}" -eq "$PACK" ] && [[ "$PACK_OF" =~ ^[0-9]+$ ]] || stop "ELM_PACK=$PACK with ELM_PACK_SHARDS=${ELM_PACK_SHARDS:-} and ELM_PACK_OF=$PACK_OF: one shard per GPU, each K of N (submit.sh --shards N --pack --only-shards ...)"
  for K in "${PACK_SHARDS[@]}"; do [[ "$K" =~ ^[0-9]+$ ]] && [ "$K" -ge 1 ] && [ "$K" -le "$PACK_OF" ] || stop "ELM_PACK_SHARDS=$ELM_PACK_SHARDS: shard $K is not one of 1..$PACK_OF"; done
  [ "${#GPUS[@]}" -ge "$PACK" ] || stop "a packed job of $PACK shards needs $PACK GPUs and sees ${#GPUS[@]} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}): submit it with submit.sh --shards N --pack (or --pack --only-shards with $PACK shards), which asks for $PACK"
fi

# The snapshot: one per job, or per chain (a job array's id), so every task of a chain runs the same code.
SNAP="$ELM_JOBS/$JOB_KEY"
if [ -e "$SNAP/.git" ]; then
  HAS=$(git -C "$SNAP" rev-parse HEAD 2>/dev/null) || stop "$SNAP is not a git worktree: remove it (docs/cluster_explorer.md f) and submit again"
  [ "$HAS" = "$ELM_HEAD" ] || stop "$SNAP holds commit ${HAS:0:7}, not ${ELM_HEAD:0:7} of this job: remove it (docs/cluster_explorer.md f) and submit again"
  SNAP_HOW="reused (made by an earlier task of this chain)"
  [ -z "${ELM_JOB_KEY:-}" ] || SNAP_HOW="reused (made by an earlier start of this hq task)"
else
  [ ! -e "$SNAP" ] || stop "$SNAP exists but is not a git worktree: remove it (docs/cluster_explorer.md f) and submit again"
  mkdir -p "$ELM_JOBS"
  git -C "$ELM_PROJECT" worktree add -q --detach --no-checkout "$SNAP" "$ELM_HEAD" \
    || stop "could not make the snapshot $SNAP of commit ${ELM_HEAD:0:7} (above)"
  # Every file of the commit except data/, core/data/ and each experiment's data/: the results are read and written
  # in the clone only (ELM_DATA_ROOT, CORE_DATA_ROOT), so a relative path to data/ can never reach an old copy here.
  git -C "$SNAP" checkout -q "$ELM_HEAD" -- . ':(exclude)data' ':(exclude,glob)*/data/**' \
    || stop "could not check out commit ${ELM_HEAD:0:7} into $SNAP (above)"
  SNAP_HOW="made now"
fi
cd "$SNAP"
source scripts/cluster/env.sh
export PYTHONPATH="$SNAP/src"    # after env.sh, which drops the login shell's PYTHONPATH: elm comes from the snapshot
export ELM_DATA_ROOT="$ELM_PROJECT"   # common/config.data_root(): every run folder, split and INDEX.md is the clone's
EXP=${ELM_EXPERIMENT:-}
if [ -n "$EXP" ]; then
  case " $ELM_EXPERIMENTS " in *" $EXP "*) ;; *) stop "ELM_EXPERIMENT=$EXP is not in the snapshot's experiments.txt (registered: ${ELM_EXPERIMENTS:-none})" ;; esac
  # the core and the experiment from the snapshot too; shared_core.common.config.data_root(): the clone's <EXP>/data/
  export PYTHONPATH="$SNAP/core/src:$SNAP/$EXP/src:$PYTHONPATH"
  export CORE_DATA_ROOT="$ELM_PROJECT/$EXP"
fi
export HF_HUB_OFFLINE=1          # a job never downloads: a missing model stops at once (download_models.sh)
echo "python: $(command -v python) | run date: ${ELM_RUN_DATE:-today} | code: ${ELM_COMMIT:-?} | gpu asked: ${ELM_GPU:-h200} | command: python $*"
echo "code snapshot: $SNAP at ${ELM_HEAD:0:7}, $SNAP_HOW | results: ${CORE_DATA_ROOT:-$ELM_DATA_ROOT}/data"
[ -z "$PACK" ] || echo "packed shard job: $PACK shards at once (${PACK_SHARDS[*]} of $PACK_OF), the command with --shard K/$PACK_OF on the job's GPUs (${GPUS[*]}) in that order"

[ -x "$ELM_ENV/bin/python" ] || stop "no environment at $ELM_ENV: sbatch scripts/cluster/setup_env.sh (docs/cluster_explorer.md b)"
[ "$(command -v python)" = "$ELM_ENV/bin/python" ] || stop "python is $(command -v python), expected $ELM_ENV/bin/python"
# The snapshot's src comes first on the path; this checks that python really imports elm from it (not the clone
# the environment installed, not another copy) and shows which model cache it reads.
ELM_SRC=$(cd "$SNAP/src" && pwd -P) || stop "no src folder in $SNAP"
ELM_FILE=$(python -c 'import os, elm; print(os.path.realpath(elm.__file__))' 2>&1) \
  || stop "python cannot import elm: $ELM_FILE (sbatch scripts/cluster/setup_env.sh installs this clone, docs/cluster_explorer.md b)"
case "$ELM_FILE" in
  "$ELM_SRC"/*) ;;
  *) stop "python imports elm from $ELM_FILE, not from the snapshot $ELM_SRC: another copy of the code comes first (sbatch scripts/cluster/setup_env.sh installs this clone, docs/cluster_explorer.md b)" ;;
esac
# An experiment's job: shared_core and the experiment's package from the snapshot as well, the same way.
for pkg in ${EXP:+shared_core:core/src "$EXP:$EXP/src"}; do
  PKG_SRC=$(cd "$SNAP/${pkg#*:}" && pwd -P) || stop "no ${pkg#*:} folder in $SNAP"
  PKG_FILE=$(python -c "import os, ${pkg%%:*}; print(os.path.realpath(${pkg%%:*}.__file__))" 2>&1) \
    || stop "python cannot import ${pkg%%:*}: $PKG_FILE"
  case "$PKG_FILE" in
    "$PKG_SRC"/*) echo "${pkg%%:*}: $PKG_FILE" ;;
    *) stop "python imports ${pkg%%:*} from $PKG_FILE, not from the snapshot $PKG_SRC: another copy of the code comes first" ;;
  esac
done
HUB_CACHE=$(python -c 'from huggingface_hub import constants; print(constants.HF_HUB_CACHE)' 2>&1) || HUB_CACHE="unknown: $HUB_CACHE"
echo "elm: $ELM_FILE | model cache: $HUB_CACHE"
# The snapshot holds exactly the submitted code: true by construction; this catches a snapshot edited by hand
# between two tasks of a chain. Pulls into the clone no longer matter.
git diff --quiet "$ELM_COMMIT" HEAD -- $(elm_job_code_paths "$EXP") \
  || stop "the snapshot $SNAP does not hold the code of commit ${ELM_COMMIT:0:7}, which this job was submitted from"
CHANGED=$(git status --porcelain --untracked-files=all -- $ELM_CODE_PATHS | grep -v '/\.nfs[0-9a-f]*$' || true)   # .nfs* = a file NFS keeps after a delete
[ -z "$CHANGED" ] || stop "code files in the snapshot $SNAP differ from its commit (never edit them): $CHANGED"
export ELM_JOB_RUNS="$ELM_LOGS/runs_$JOB_KEY.txt"   # filled by runs.write_run_card
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# The command's exit status (a packed job: the one status run_pack forms from its N) decides what happens to the
# tasks still waiting in a chain (submit.sh --chain):
#   0        it ended normally. If every run the chain wrote is complete (run.json status), nothing is left to
#            resume: the waiting tasks are cancelled. If one ended partial or started, they continue it.
#   143/137  python was killed (SIGTERM or SIGKILL: the time limit, scancel, the memory limit): the next task
#            resumes the run, so nothing is cancelled.
#   other    a Python error (a refused run, a missing file, a bug): every waiting task would load the model and
#            fail the same way, so they are cancelled; the job still publishes, then ends with that status.
# The snapshot is removed when nothing will use it any more and the job ended well (exit 0, and no task of the
# chain waits for it); otherwise it is kept: for the next task, or for a look at a failed job.
cancel_waiting() {
  [ -n "${SLURM_ARRAY_JOB_ID:-}" ] || return 0
  echo "job.sh: $1: cancelling the waiting tasks of array $SLURM_ARRAY_JOB_ID"
  scancel --state=PENDING "$SLURM_ARRAY_JOB_ID" || true
}
LAST_TASK=1                      # a single job, or the last task of an array: no task follows
if [ -n "${SLURM_ARRAY_JOB_ID:-}" ] && [ -n "${SLURM_ARRAY_TASK_MAX:-}" ] && [ "${SLURM_ARRAY_TASK_ID:-}" != "$SLURM_ARRAY_TASK_MAX" ]; then
  LAST_TASK=0
fi
# run_pack ARGS: a packed job's shard commands at once, `python ARGS --shard K/N` for each of its shards (1..N, or
# PACK_SHARDS of PACK_OF), the k-th on the k-th GPU, each with its own
# log (<name>_shard<K>_<jobid>.log, a chain: <name>_shard<K>_<arrayid>_<task>.log) and its own list of the runs it
# writes (merged into $ELM_JOB_RUNS when all ended, so no two processes append to one file). It waits for all N; a
# shard that fails does not stop the others (they run to their end, as separate shard jobs would). One status for the
# job, read by the rules below: a Python error of any shard (the first, in shard order), else a kill (143/137), else 0.
run_pack() {
  local k K rc err=0 killed=0 id=${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID:-}}
  id=${id:-${SLURM_JOB_ID:-local}}
  PIDS=(); LOGS=(); mkdir -p "$ELM_LOGS"
  for k in $(seq 1 "$PACK"); do            # the k-th GPU runs shard K of N (PACK_SHARDS, PACK_OF: above)
    K=${PACK_SHARDS[k-1]}
    LOGS[k]="$ELM_LOGS/${SLURM_JOB_NAME:-job}_shard${K}_$id.log"
    CUDA_VISIBLE_DEVICES=${GPUS[k-1]} ELM_JOB_RUNS="${ELM_JOB_RUNS%.txt}_shard$K.txt" python "$@" --shard "$K/$PACK_OF" > "${LOGS[k]}" 2>&1 &
    PIDS[k]=$!
    echo "job.sh: shard $K/$PACK_OF started on GPU ${GPUS[k-1]} (pid ${PIDS[k]}), log ${LOGS[k]}"
  done
  for k in $(seq 1 "$PACK"); do
    K=${PACK_SHARDS[k-1]}
    wait "${PIDS[k]}"; rc=$?
    echo "job.sh: shard $K/$PACK_OF ended with exit status $rc"
    case "$rc" in
      0) ;;
      137|143) [ "$killed" != 0 ] || killed=$rc ;;
      *) [ "$err" != 0 ] || err=$rc
         tail -n 5 "${LOGS[k]}" | sed "s/^/  shard $K | /" >&2 ;;
    esac
  done
  { [ ! -f "$ELM_JOB_RUNS" ] || cat "$ELM_JOB_RUNS"
    for K in "${PACK_SHARDS[@]}"; do [ ! -f "${ELM_JOB_RUNS%.txt}_shard$K.txt" ] || cat "${ELM_JOB_RUNS%.txt}_shard$K.txt"; done
  } | awk 'NF && !seen[$0]++' > "$ELM_JOB_RUNS.tmp" && mv "$ELM_JOB_RUNS.tmp" "$ELM_JOB_RUNS"
  [ "$err" = 0 ] || return "$err"
  return "$killed"
}
# The publish: CAA's runs with scripts/cluster/push_results.py, an experiment's with core's (its <EXP>/data/ only).
PUSH=(scripts/cluster/push_results.py)
[ -z "$EXP" ] || PUSH=(core/scripts/push_results.py --experiment "$EXP")
set +e
if [ -n "$PACK" ]; then
  run_pack "$@"
else
  python "$@"
fi
RC=$?
set -e
CHAIN_ENDS=$LAST_TASK; LEFT_OPEN=0
case "$RC" in
  0)
    UNFINISHED=$(python "${PUSH[@]}" --unfinished) \
      || UNFINISHED="(the list of the runs this job wrote could not be read, above)"
    if [ -z "$UNFINISHED" ]; then
      cancel_waiting "the command finished and every run it wrote is complete"
      CHAIN_ENDS=1
    elif [ -n "${ELM_JOB_KEY:-}" ]; then
      # hq starts a task again only when its worker was lost; a command that ends by itself with a run left open
      # would be shown as finished: the task ends as failed instead (status 3), the runs stay to be resumed
      echo "job.sh: the command ended but left runs that are not complete, and hq does not start a task that ended again: submit it again with --run-date ${ELM_RUN_DATE:-<its date>}: $UNFINISHED" >&2
      LEFT_OPEN=1
    else
      echo "job.sh: not complete (a waiting task of a chain, or the checks job of submit.sh --checks-job, continues it): $UNFINISHED"
    fi ;;
  137|143)
    echo "job.sh: python was killed (exit $RC: the time limit, scancel or the memory limit); a waiting task of a chain resumes the run" ;;
  *)
    echo "job.sh: python failed with exit status $RC (above)" >&2
    cancel_waiting "every waiting task would fail the same way"
    CHAIN_ENDS=1 ;;
esac

LABEL="${SLURM_JOB_NAME:-job} ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-}}"
[ -z "${ELM_JOB_KEY:-}" ] || LABEL="hq task $ELM_JOB_KEY"
timeout 600 python "${PUSH[@]}" --job --label "$LABEL" \
  || echo "job.sh: the results are not on GitHub yet (above). They are safe in $ELM_PROJECT; the next submit.sh pushes them (plain git), or scripts/cluster/sync.sh (a CPU job) when GitHub has new commits meanwhile."
# Whether this node reaches GitHub, also for a job that wrote no run (it pushes nothing, so the lines above
# cannot show it): a read-only query of the remote's branches.
if REMOTE_OUT=$(timeout 60 git -C "$ELM_PROJECT" ls-remote --heads origin 2>&1); then
  echo "GitHub: reachable from $(hostname) (git ls-remote origin)"
else
  echo "GitHub: NOT reachable from $(hostname) (git ls-remote origin): $(printf '%s\n' "$REMOTE_OUT" | tail -n 1)"
fi
# An hq task's backup (submit.sh --hq without --no-backup): hq queues no job after another, so the complete runs this
# task listed go to Hugging Face here, after the publish, whatever the command's outcome, as the backup job of an
# sbatch submission sends them (afterany: a command that failed after one complete run still has that run backed up;
# CAA's runs: scripts/offsite/backup.py; an experiment's: core/scripts/backup.py). The card waits meanwhile; a
# second backup at the same time waits for the first (the claim offsite-backup), at most the 30 minutes given here.
if [ -n "${ELM_BACKUP:-}" ]; then
  BACKUP_CMD=(scripts/offsite/backup.py)
  [ -z "$EXP" ] || BACKUP_CMD=(core/scripts/backup.py --experiment "$EXP")
  timeout 1800 python "${BACKUP_CMD[@]}" --runs-file "$ELM_JOB_RUNS" \
    || echo "job.sh: the backup to Hugging Face did not go through (above); the runs are in $ELM_PROJECT: back them up by hand (docs/offsite_data.md)"
fi
cd "$ELM_PROJECT"
if [ "$RC" = 0 ] && [ "$CHAIN_ENDS" = 1 ]; then
  if git -C "$ELM_PROJECT" worktree remove --force "$SNAP"; then
    echo "code snapshot removed: $SNAP"
    [ -z "${ELM_JOB_KEY:-}" ] || rm -f "$ELM_LOGS/job_$ELM_JOB_KEY.sh"    # the hq task's own copy of this file (submit.sh --hq)
  else
    echo "job.sh: the code snapshot $SNAP could not be removed (above); remove it by hand (docs/cluster_explorer.md f)"
  fi
elif [ "$CHAIN_ENDS" = 1 ]; then
  echo "code snapshot kept for a look at the failure: $SNAP (remove it: git -C $ELM_PROJECT worktree remove --force $SNAP)"
else
  echo "code snapshot kept for the next task of the chain: $SNAP"
fi
echo "done $(date)"
[ "$RC" != 0 ] || [ "$LEFT_OPEN" = 0 ] || exit 3
exit "$RC"
