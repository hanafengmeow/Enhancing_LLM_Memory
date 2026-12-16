#!/bin/bash
# Submit a GPU job on the cluster (run it on a login node, from the clone ~/Enhancing_LLM_Memory):
#   scripts/cluster/submit.sh [--platform P] [--hours H] [--chain N | --shards N [--pack] | --checks-job] [--gpu CARD|none]
#                             [--mem SIZE] [--partition P] [--run-date YYYY-MM-DD]
#                             [--only-shards K,... [--merge-after IDS]]
#                             [--name NAME] [--after IDS] [--no-backup] [--mail] [--no-sync] [--dry-run] <script.py> [args]
#   scripts/cluster/submit.sh [--platform P] --job <folder>/jobs/<name>.job [the options above, which override the job's]
#   scripts/cluster/submit.sh --hq [--priority N] [--min-minutes M] [--crash-limit N] [--gpu CARD] [--gpus N] [--pool P] [--name NAME]
#                             [--run-date YYYY-MM-DD] [--no-backup] [--no-sync] [--dry-run] (<script.py> [args] | --job FILE)
#
#   --platform P the cluster: scripts/cluster/platforms/<P>.sh (default explorer, the only one written): the account,
#                the partitions, the per-user limits, how to ask for a card (env.sh ELM_PLATFORM)
#   --job FILE   a job spec, written once without anything of a platform: the script and its arguments, and the
#                resources as the options below take them. Only comments, blank lines and these assignments:
#                  JOB_SCRIPT=<script.py>  JOB_ARGS=(<its arguments>)  JOB_GPU=h200|a100|none  JOB_HOURS=H  JOB_CHAIN=N
#                  JOB_SHARDS=N  JOB_PACK=1  JOB_CHECKS=1 (--checks-job)  JOB_MEM=SIZE  JOB_NAME=NAME
#                each value one word, JOB_ARGS one bracketed array. An option given on the command line wins over the
#                spec's value (JOB_PACK=1 and JOB_CHECKS=1 have no command-line negation); the script's arguments come
#                from the spec only. An experiment's specs live in its jobs/ folder (structure.md section 6)
#   --hours H    time limit of each job, whole hours from 1 to 8 (default 8, the maximum of partition gpu; gpu-short: 2)
#   --partition P  a GPU partition of the platform with its limit of hours (ELM_GPU_PARTITIONS; Explorer: gpu, the
#                default, up to 8 h, or gpu-short, up to 2 h, whose QOS gives a short job an earlier start, or
#                gpu-interactive, up to 2 h, with its own limit of 2 running and 4 submitted jobs)
#   --run-date D the run date the job writes under (ELM_RUN_DATE, the <date> of <date>_<model>_<tag>; default today):
#                the date a run was started, to continue it on another day (a run folder is named by its first day,
#                so the same command submitted the next day would start a new run: 2026-10-19)
#   --chain N    a serial job array of N tasks (--array=1-N%1): each task starts when the one
#                before ends and resumes the same run; waiting tasks are cancelled once the run is
#                complete, or when a task fails with an error (job.sh)
#   --shards N   N separate GPU jobs that run AT THE SAME TIME, each the same command with --shard K/N (shard K of N:
#                papers K, K+N, ... into its own run folder <tag>.shard<K>of<N>; common/shards.py), plus one CPU job
#                on partition short that waits for all N (afterok) and runs the same command with --merge-shards N
#                from the same commit: it merges the shard folders into the run <date>_<model>_<tag> and publishes
#                it. Only the stages whose papers are independent take --shard (filter's measure path, gap, steer).
#                With --chain M each shard is a chain of M tasks (a job array that resumes its shard run; a run of
#                the full design needs hundreds of GPU hours a shard) and the merge waits for every task to end
#                (afterany: a chain's waiting tasks are cancelled once its run is complete; the merge itself refuses
#                shards that are not complete). Logs: <name>_shard<K>_<jobid>.log (chains: <name>_shard<K>_<arrayid>_<task>.log)
#                and <name>_merge_<jobid>.log
#   --only-shards K,...  with --shards N: submit only these shards of the N (e.g. 1,2,3), the same commands as --shards N
#                gives them. For a run whose other shards are still queued or running: the next wave of a gpu-short run
#                goes in for the shards that are free, so both of the partition's 2 running places stay used
#                (2026-10-31: wave 2 of the temperature 1.3 sampling waited 1 h for shard 4 with one place idle). Without
#                --merge-after no merge and no backup are queued (a merge before the other shards end would refuse);
#                the submission of the last shards gives --merge-after with the ids of the ones before. With --pack: ONE job
#                with one GPU per listed shard (at least 2), each running its shard K of N (ELM_PACK_SHARDS, ELM_PACK_OF),
#                so a run's N shards can fill several whole nodes: --shards 16 --pack --only-shards 1,...,8 and again
#                with 9,...,16 (AICR, 2026-12-07: two 8-card B200 nodes)
#   --merge-after IDS  with --only-shards: the merge also waits for these jobs to end, any outcome (afterany, IDS =
#                job ids joined by ":", an array's id for all its tasks): the shards submitted earlier
#   --pack       with --shards N (N up to env.sh's ELM_GPU_MAX_GPUS, 4): ONE GPU job with N GPUs (--gres=gpu:<G>:N);
#                refused on partition gpu, whose QOS allows 1 GPU per job (env.sh ELM_GPU_MAX_PER_JOB, 2026-10-18)
#                instead of N jobs, because Research Computing's epilog kills every process of ours on a node when one
#                of our jobs there ends (docs/cluster_explorer.md d): a shard ending in its own job killed the shards next to
#                it. submit.sh passes N as ELM_PACK=N and the command without --shard; job.sh starts it N times at
#                once, each with --shard K/N on the K-th GPU the job sees (CUDA_VISIBLE_DEVICES), its output in
#                <name>_shard<K>_<jobid>.log (a chain: <name>_shard<K>_<arrayid>_<task>.log), waits for all, and
#                decides the chain and the publish once from the N exit statuses (job.sh). With --chain M it is one
#                job array of M tasks, each resuming all N shard runs: M jobs for partition gpu's limit, not N x M.
#                RAM: --mem, else N x job.sh's 48G; CPUs: N x job.sh's 4. The merge job as for --shards
#   --checks-job the vectors stage in two jobs: the GPU job runs the command with --no-checks (differences, states,
#                vectors, typical norm; run.json partial) and a CPU job on partition short (2 h, 4 CPUs, 16 GB) waits
#                for it (afterok) and runs the same command with --checks-only (the checks and the README, no
#                model, from the same commit). The checks are 20 minutes and more of CPU work on 2,840 papers,
#                during which a GPU would sit idle (Research Computing cancels idle GPU jobs, 2026-10-15). Logs:
#                <name>_<jobid>.log and <name>_checks_<jobid>.log. Only scripts/vectors/build.py takes the flags
#   --gpu G      h200 (default) or a100, the 80 GB one that holds Qwen3-32B (the platform file's elm_gpu_args:
#                Explorer --gres=gpu:h200:1, or --gres=gpu:a100:1 --constraint=a100@80g); the job log names it. none:
#                a CPU job on the platform's CPU partition, no GPU (ELM_GPU=none), for CPU work on files only the
#                clone holds (e.g. an analysis of states_tune.pt); a GPU job never does CPU-only work (Research
#                Computing cancels idle GPUs)
#   --mem SIZE   RAM of the GPU job, sbatch --mem (e.g. 64G; default: job.sh's 48G). The checks job keeps 16G
#   --name NAME  job name and log name (default: <stage>_<script>, e.g. filter_run_local)
#   --mail       e-mail to $USER@northeastern.edu when the job ends or fails
#   --no-sync    do not bring the clone up to date first: the job runs the clone's current commit
#   --after IDS  start only after these jobs ended well (sbatch --dependency=afterok:IDS, IDS = job ids joined by ":";
#                a job that cannot start because one failed is removed, --kill-on-invalid-dep): a chain of stages
#                submitted at once (gap merge -> label -> split -> vectors) that needs nobody logged in
#   --no-backup  no backup job. By default a GPU submission also queues one CPU job on partition short that starts when
#                its last job ends, whatever the outcome (afterany: the merge of a sharded run, the checks job, or the
#                job or chain itself), and backs up to Hugging Face the complete runs that job listed in its
#                $ELM_LOGS/runs_<jobid>.txt (scripts/offsite/backup.py --runs-file; docs/offsite_data.md; user,
#                2026-10-20). A run that is not complete is not backed up. Log: <name>_backup_<jobid>.log. A backup
#                job that cannot be queued is reported and the experiment stays queued. --gpu none queues none
#   --dry-run    print the sbatch command(s) instead of submitting (no sync)
#   --hq         put the job on HyperQueue's task list instead of calling sbatch (the platform's ELM_HQ; Explorer, tried
#                2026-11-12; docs/cluster_explorer.md d): hq's allocation queues hold workers on the GPU partitions, and a
#                worker that gets a card takes the waiting task of the highest --priority that fits it. The task is
#                this same job.sh: the same snapshot, publish and run date. A task its worker's time limit cuts goes
#                back on the list and the next worker resumes the run, so a chain, hours and a partition mean nothing
#                here: --hours, --chain and --partition are refused (a job spec's JOB_HOURS and JOB_CHAIN are left
#                unused, and said so), and so are --shards, --pack, --checks-job, --after, --mail and --gpu none.
#                --gpu a100: any worker with at least the A100's 80 GB, the H200 too, whichever comes first; --gpu h200
#                (default): the H200 only (the platform's elm_hq_vram). The backup runs at the end of the task itself,
#                whatever the command's outcome (job.sh, ELM_BACKUP), since hq queues no job after another;
#                --no-backup leaves it out. Log:
#                <name>_<key>_<start>.log, <key> = hq_<date>-<time>_<name>_<pid>, <start> counting the task's starts
#                from 0; the task runs its own copy of job.sh, job_<key>.sh in the logs' folder, taken at submission
#   --priority N     with --hq: the task's priority, a whole number, the higher first (default 0)
#   --min-minutes M  with --hq: the time a worker must have left to take the task (default 20: a run that resumes needs
#                the model load and some batches; a command that cannot resume needs its whole time)
#   --gpus N     with --hq: the task asks for N cards in one worker, and (without --pool) for N times the card's memory
#                (default 1). For a model larger than one card, which the model code spreads over all the cards it sees:
#                Llama 3.3 70B in bf16 (about 141 GB) on two H200 (--gpus 2: gpus/nvidia=2, vram=282). Only a worker
#                started on N cards takes it (docs/cluster_explorer.md d); refused without --hq (sbatch's jobs: --shards --pack)
#   --pool P     with --hq: only the workers of pool P take the task, and it asks for no card memory (a pool's queue
#                is made for one card: the platform's ELM_HQ_POOLS, P:CARD; AICR: rtx, the RTX PRO 6000 workers, the
#                only way a task reaches that card there; Explorer: ta is listed, but no poolta queue or worker exists
#                there, so a --pool ta task is accepted and waits for ever: docs/cluster_explorer.md d). A pool's
#                workers declare the resource pool<P> (poolrtx) and no vram, so a task without --pool never runs on
#                them: cards kept for one line of work. --gpu must be the pool's card. A pool's name is letters and
#                digits only (hq v0.27.0 refuses "_" and "-" in a resource name; platforms/explorer.sh)
#   --crash-limit N  with --hq: how often the task may lose its worker unexpectedly before hq marks it failed (default
#                10). A worker that ends at its time limit does not count; a worker killed with our other processes
#                when one of our jobs on its node ends (Research Computing's epilog, docs/cluster_explorer.md d) does
#
# First the clone is brought up to date with plain git only (a login node never runs our Python: user, 2026-10-15,
# after the login node killed push_results.py --sync three times): git fetch; refuse while code files or complete
# run folders are uncommitted (the Python publish that commits runs is job.sh's end, the laptop, or the CPU job
# scripts/cluster/sync.sh); push the clone's own commits (results committed by jobs); pull GitHub's new commits as a
# fast-forward, and after a pull start again from the pulled commit (--no-sync), so the job spec, the registry and the
# platform's settings are the pulled ones. Refused when both sides have new commits (a rebase: sync.sh); when only the
# push fails, the code is still GitHub's, the job is submitted and the results wait. The job then runs exactly the clone's commit at this moment
# (ELM_HEAD; its last code commit is ELM_COMMIT): job.sh makes a snapshot of it, $ELM_JOBS/<job id> (a git
# worktree without data/), runs python there and writes the results into this clone's data/, so later pulls
# never change a queued or running job. <script.py> is relative to the project root, e.g.
# scripts/filter/run_local.py. A script in a registered experiment folder (experiments.txt: <name>/scripts/...) is an
# experiment's job (so is core/scripts/<verb>.py --experiment <name>): its code commit is that of core/ and <name>/
# (env.sh elm_job_code_paths), job.sh runs it with
# shared_core and the experiment from the snapshot and its results in the clone's <name>/data/, and its runs are
# published and backed up by core/scripts/ (structure.md section 6). Every GPU job runs on the platform's GPU partition
# (or --partition) under the account $ELM_ACCOUNT (env.sh). All tasks share the submission date as their run date, so
# they write into the same run folder. Logs: ~/elm_logs/<name>_<jobid>.log (job arrays: <name>_<arrayid>_<task>.log).
set -eo pipefail
usage() { awk 'NR > 1 && !/^#/ { exit } NR > 1' "$0" | sed 's/^# \{0,1\}//'; }   # the comment lines above
unset ELM_PACK ELM_PACK_SHARDS ELM_PACK_OF   # only a packed job's --export sets them (below): a stray one in the login shell never reaches a job
unset ELM_EXPERIMENT CORE_DATA_ROOT CORE_EXPERIMENT   # the same: only an experiment's job gets them (--export, job.sh)

# The resource options start unset: a job spec (--job) fills what the command line left out, then the defaults.
HOURS=""; CHAIN=""; SHARDS=""; PACK=""; CHECKS=""; GPU=""; MEM=""; NAME=""; MAIL=0; DRY=0; SYNC=1; AFTER=""; PARTITION_ASKED=""; RUN_DATE=""; BACKUP=1
ONLY=""; MERGE_AFTER=""
HQ=0; PRIORITY=""; MIN_MINUTES=""; CRASH_LIMIT=""; POOL=""; POOL_GIVEN=0; HQ_GPUS=""; GPUS_GIVEN=0
PLATFORM=""; SPEC=""
ORIG_ARGS=("$@")   # every option as given: submit.sh starts again with them after a pull (below)
while [ $# -gt 0 ]; do
  case "$1" in
    --hours) HOURS="$2"; shift 2 ;;
    --chain) CHAIN="$2"; shift 2 ;;
    --shards) SHARDS="$2"; shift 2 ;;
    --pack) PACK=1; shift ;;
    --checks-job) CHECKS=1; shift ;;
    --gpu) GPU="$2"; shift 2 ;;
    --mem) MEM="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --mail) MAIL=1; shift ;;
    --no-sync) SYNC=0; shift ;;
    --no-backup) BACKUP=0; shift ;;
    --after) AFTER="$2"; shift 2 ;;
    --only-shards) ONLY="$2"; shift 2 ;;
    --merge-after) MERGE_AFTER="$2"; shift 2 ;;
    --partition) PARTITION_ASKED="$2"; shift 2 ;;
    --run-date) RUN_DATE="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --platform) PLATFORM="$2"; shift 2 ;;
    --job) SPEC="$2"; shift 2 ;;
    --hq) HQ=1; shift ;;
    --priority) PRIORITY="$2"; shift 2 ;;
    --min-minutes) MIN_MINUTES="$2"; shift 2 ;;
    --crash-limit) CRASH_LIMIT="$2"; shift 2 ;;
    --pool) POOL="$2"; POOL_GIVEN=1; shift 2 ;;
    --gpus) HQ_GPUS="$2"; GPUS_GIVEN=1; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --*) echo "submit.sh: unknown option $1" >&2; usage >&2; exit 2 ;;
    *) break ;;
  esac
done
# An empty --pool would otherwise read as no pool, and the task would run on any worker with the card's memory.
[ "$POOL_GIVEN" = 0 ] || [ -n "$POOL" ] || { echo "submit.sh: --pool needs a pool's name, got an empty value" >&2; exit 2; }
# The sync (see the top): before anything is read from the clone (a job spec, a script, the registry, the platform's
# settings), so all of them are the pulled commit's. It runs in a subshell: env.sh's exported defaults (the account,
# the limits, the folders) stay there. After a pull submit.sh starts again from the pulled commit with the same options
# and --no-sync (2026-11-13: hq task 29 got new code with the old spec's arguments; code-review of ac8f21b: a spec
# only on GitHub was refused before the pull, and the re-exec kept the old platform's exported defaults).
PROJECT="$(cd "$(dirname "$0")/../.." && pwd)"
# Uncommitted code in the clone (code is changed on the laptop and pulled) stops the submission; .nfs* is a file NFS
# keeps after a delete, not code. Needs $ELM_CODE_PATHS (env.sh). Checked before the sync and again before submitting.
refuse_changed_code() {
  local changed
  changed=$(git -C "$PROJECT" status --porcelain --untracked-files=all -- $ELM_CODE_PATHS | grep -v '/\.nfs[0-9a-f]*$' || true)
  [ -z "$changed" ] || { echo "submit.sh: code files in $PROJECT differ from its commit (code is changed on the laptop and pulled): $changed" >&2; exit 1; }
}
if [ "$DRY" = 0 ] && [ "$SYNC" = 1 ]; then
  set +e            # the subshell's exit status is read below; inside it every failing command stops it (set -e)
  (
  set -e
  export ELM_PROJECT="$PROJECT"
  [ -z "$PLATFORM" ] || export ELM_PLATFORM="$PLATFORM"
  source "$PROJECT/scripts/cluster/env.sh"
  sync_results_sh="$PROJECT/scripts/cluster/sync.sh"
  refuse() { echo "submit.sh: $*" >&2; echo "submit.sh: nothing was submitted." >&2; exit 1; }
  refuse_changed_code
  git -C "$PROJECT" fetch -q origin main || refuse "git fetch origin main failed (above): GitHub's code could not reach the clone."
  # data/INDEX.md is rebuilt from the run.json files by every publish (common/index.py); a running job rewrites it in
  # the clone with each run card, and that copy would make the fast-forward refuse: put the committed one back.
  if [ -n "$(git -C "$PROJECT" status --porcelain --untracked-files=no -- data/INDEX.md)" ]; then
    git -C "$PROJECT" checkout -q -- data/INDEX.md
    echo "submit.sh: data/INDEX.md was rewritten by a running job; the committed one is back (every publish rebuilds it)"
  fi
  # Uncommitted result files: a run a job is still writing (its run.json not "complete") is fine; a complete run that
  # no job committed (its publish failed) needs the Python publish, which never runs here. CAA's runs are under
  # data/runs, an experiment's under <name>/data/runs.
  COMPLETE=(); WRITING=()
  RUNS_DIRS=(data/runs); for e in $ELM_EXPERIMENTS; do RUNS_DIRS+=("$e/data/runs"); done
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    f=${line:3}; d=$(dirname "$f"); card=""
    while [ "$d" != "data/runs" ] && [[ "$d" != */data/runs ]] && [ "$d" != "." ] && [ "$d" != "/" ]; do
      [ ! -f "$PROJECT/$d/run.json" ] || { card="$PROJECT/$d/run.json"; break; }
      d=$(dirname "$d")
    done
    # a file the run keeps out of git (over 95 MB: publish.py lists it in the run's not_in_git.txt) is not uncommitted
    if [ -n "$card" ] && [ -f "$PROJECT/$d/not_in_git.txt" ] && cut -f1 "$PROJECT/$d/not_in_git.txt" | grep -qxF -- "${f#"$d"/}"; then continue; fi
    if [ -n "$card" ] && grep -q '"status": *"complete"' "$card"; then COMPLETE+=("$d"); else WRITING+=("${d#data/runs/}"); fi
  done < <(git -C "$PROJECT" status --porcelain --untracked-files=all -- "${RUNS_DIRS[@]}" | grep -v '/\.nfs[0-9a-f]*$' || true)
  unique() { printf '%s\n' "$@" | sort -u | tr '\n' ' '; }
  [ "${#COMPLETE[@]}" -eq 0 ] || refuse "complete runs in $PROJECT are not committed: $(unique "${COMPLETE[@]}")(a job's publish failed). A login node never runs our Python, so submit.sh cannot commit them: run $sync_results_sh (a CPU job that commits every complete run, rebases onto GitHub and pushes; log in \$ELM_LOGS/sync_<jobid>.log), wait for it, then submit again."
  [ "${#WRITING[@]}" -eq 0 ] || echo "submit.sh: runs still being written by jobs, not committed (fine): $(unique "${WRITING[@]}")"
  AHEAD=$(git -C "$PROJECT" rev-list --count origin/main..HEAD)
  BEHIND=$(git -C "$PROJECT" rev-list --count HEAD..origin/main)
  if [ "$AHEAD" -gt 0 ]; then
    # commits made by jobs here (results) and never pushed: a plain push, if a fast-forward
    if git -C "$PROJECT" push -q origin main; then
      echo "submit.sh: pushed $AHEAD commit(s) of this clone to GitHub"
    elif [ "$BEHIND" -gt 0 ]; then
      refuse "the clone has $AHEAD commit(s) that are not on GitHub (results committed by jobs) and GitHub has $BEHIND new commit(s): the push was rejected (above) and only a rebase joins them, which never runs on a login node: run $sync_results_sh (a CPU job: commit, rebase, push), wait for it, then submit again."
    else
      echo "submit.sh: NOT pushed (above): $AHEAD commit(s) of this clone wait for the next submit.sh or $sync_results_sh; the clone has GitHub's code: submitting" >&2
    fi
  fi
  if [ "$BEHIND" -gt 0 ]; then
    git -C "$PROJECT" pull -q --ff-only origin main || refuse "git pull --ff-only origin main failed (above): GitHub's $BEHIND new commit(s) could not be brought in."
    echo "submit.sh: pulled $BEHIND commit(s) from GitHub; the clone is at $(git -C "$PROJECT" rev-parse --short HEAD)"
  fi
  [ "$BEHIND" -eq 0 ] || exit 10      # pulled: start again below
  )
  SYNC_RC=$?
  set -e
  [ "$SYNC_RC" = 0 ] || [ "$SYNC_RC" = 10 ] || exit "$SYNC_RC"
  if [ "$SYNC_RC" = 10 ]; then
    echo "submit.sh: starting again from $(git -C "$PROJECT" rev-parse --short HEAD), so the job spec, the registry, the platform's settings and this script are the pulled ones"
    exec bash "$PROJECT/scripts/cluster/submit.sh" --no-sync "${ORIG_ARGS[@]}"
  fi
fi
# A task on HyperQueue's list has no chain, hours or partition of its own (its workers' allocation queues have them), and
# the options that add jobs or change the command are sbatch's: refused, not dropped.
if [ "$HQ" = 1 ]; then
  for o in "--hours:$HOURS" "--chain:$CHAIN" "--shards:$SHARDS" "--pack:$PACK" "--checks-job:$CHECKS" "--after:$AFTER" \
           "--partition:$PARTITION_ASKED" "--only-shards:$ONLY" "--merge-after:$MERGE_AFTER" "--mail:${MAIL#0}"; do
    [ -z "${o#*:}" ] || { echo "submit.sh: ${o%%:*} does not go with --hq: a task on HyperQueue's list runs in whatever worker takes it and resumes in the next one (see --help)" >&2; exit 2; }
  done
elif [ -n "$PRIORITY$MIN_MINUTES$CRASH_LIMIT$POOL" ]; then
  echo "submit.sh: --priority, --min-minutes, --crash-limit and --pool go with --hq" >&2; exit 2
elif [ "$GPUS_GIVEN" = 1 ]; then
  echo "submit.sh: --gpus goes with --hq (a HyperQueue task on N cards of one worker); an sbatch job on several cards is --shards N --pack" >&2; exit 2
fi
if [ -n "$SPEC" ]; then
  [ $# -eq 0 ] || { echo "submit.sh: --job $SPEC names the script and its arguments; leave them off the command line: $*" >&2; exit 2; }
  [ -f "$PROJECT/$SPEC" ] || { echo "submit.sh: no such job spec in the project: $SPEC" >&2; exit 2; }
  # an assignment of one word or of one bracketed array, and nothing after it, so no line joins the next: outside the
  # array no blank, quote, backslash, ; & | ` $ < > ( ); inside it words and quotes closed on the same line
  # ('...', or "..." without $ ` \), none of ; & | ` $ < > ( ) \ outside the quotes
  WORD='[^][:space:];&|`$<>()\\"'"'"']*'
  ARRAY='\(([^]();&|`$<>\\"'"'"']|'"'"'[^'"'"']*'"'"'|"[^"$`\\]*")*\)'
  BAD=$(grep -nvE "^[[:space:]]*(#.*)?\$|^JOB_(SCRIPT|ARGS|GPU|HOURS|CHAIN|SHARDS|PACK|CHECKS|MEM|NAME)=($ARRAY|$WORD)\$" "$PROJECT/$SPEC" || true)
  [ -z "$BAD" ] || { echo "submit.sh: $SPEC may hold only comments, blank lines and JOB_<NAME>= assignments (see --help): $BAD" >&2; exit 2; }
  JOB_ARGS=()
  source "$PROJECT/$SPEC"
  [ -n "${JOB_SCRIPT:-}" ] || { echo "submit.sh: $SPEC sets no JOB_SCRIPT" >&2; exit 2; }
  set -- "$JOB_SCRIPT" "${JOB_ARGS[@]}"
  HOURS=${HOURS:-${JOB_HOURS:-}}; CHAIN=${CHAIN:-${JOB_CHAIN:-}}; SHARDS=${SHARDS:-${JOB_SHARDS:-}}; PACK=${PACK:-${JOB_PACK:-}}
  CHECKS=${CHECKS:-${JOB_CHECKS:-}}; GPU=${GPU:-${JOB_GPU:-}}; MEM=${MEM:-${JOB_MEM:-}}; NAME=${NAME:-${JOB_NAME:-}}
  if [ "$HQ" = 1 ]; then
    [ -z "$SHARDS$PACK$CHECKS" ] || { echo "submit.sh: $SPEC sets JOB_SHARDS, JOB_PACK or JOB_CHECKS, which do not go with --hq (see --help)" >&2; exit 2; }
    [ -z "$HOURS$CHAIN" ] || echo "submit.sh: --hq leaves the spec's JOB_HOURS=${JOB_HOURS:-} and JOB_CHAIN=${JOB_CHAIN:-} unused: a cut task resumes in the next worker"
    HOURS=""; CHAIN=""
  fi
fi
[ $# -ge 1 ] || { usage >&2; exit 2; }
SCRIPT="$1"; shift
# The platform's settings (the partitions and their hours, the limits, how to ask for a card) are needed to check the options.
export ELM_PROJECT="$PROJECT"
[ -z "$PLATFORM" ] || export ELM_PLATFORM="$PLATFORM"
source "$PROJECT/scripts/cluster/env.sh"
if [ "$HQ" = 1 ]; then
  [ -n "${ELM_HQ:-}" ] || { echo "submit.sh: --hq: no HyperQueue on platform $ELM_PLATFORM (its platform file sets no ELM_HQ)" >&2; exit 2; }
  PRIORITY=${PRIORITY:-0}; MIN_MINUTES=${MIN_MINUTES:-20}; CRASH_LIMIT=${CRASH_LIMIT:-10}; [ "$GPUS_GIVEN" = 1 ] || HQ_GPUS=1   # an empty --gpus is refused below, never read as 1
  [[ "$PRIORITY" =~ ^-?[0-9]+$ ]] || { echo "submit.sh: --priority needs a whole number, got $PRIORITY" >&2; exit 2; }
  [[ "$MIN_MINUTES" =~ ^[0-9]+$ ]] && [ "$MIN_MINUTES" -ge 1 ] || { echo "submit.sh: --min-minutes needs whole minutes >= 1, got $MIN_MINUTES" >&2; exit 2; }
  [[ "$CRASH_LIMIT" =~ ^[0-9]+$ ]] && [ "$CRASH_LIMIT" -ge 1 ] || { echo "submit.sh: --crash-limit needs a number >= 1, got $CRASH_LIMIT" >&2; exit 2; }
  [[ "$HQ_GPUS" =~ ^[1-9][0-9]*$ ]] || { echo "submit.sh: --gpus needs a whole number of cards >= 1, got $HQ_GPUS" >&2; exit 2; }
  [ -z "$MEM" ] || { echo "submit.sh: --mem does not go with --hq: the RAM is that of the worker's allocation (its queue's sbatch options)" >&2; exit 2; }
fi
HOURS=${HOURS:-8}; CHAIN=${CHAIN:-1}; SHARDS=${SHARDS:-0}; PACK=${PACK:-0}; CHECKS=${CHECKS:-0}; GPU=${GPU:-h200}
PARTITION=$ELM_GPU_PARTITION
# A platform whose cards sit on partitions of their own (AICR) names them per card, the first the default
# (elm_card_partitions); elsewhere every GPU partition takes every card. An unknown card is refused below (elm_gpu_args).
CARD_PARTITIONS=""
if [ "$GPU" != none ] && declare -F elm_card_partitions >/dev/null && CARD_PARTITIONS=$(elm_card_partitions "$GPU"); then
  PARTITION=${CARD_PARTITIONS%% *}
fi
[[ "$HOURS" =~ ^[0-9]+$ ]] && [ "$HOURS" -ge 1 ] || { echo "submit.sh: --hours needs whole hours, got $HOURS" >&2; exit 2; }
[[ "$CHAIN" =~ ^[0-9]+$ ]] && [ "$CHAIN" -ge 1 ] || { echo "submit.sh: --chain needs a number >= 1, got $CHAIN" >&2; exit 2; }
[[ "$SHARDS" =~ ^[0-9]+$ ]] && { [ "$SHARDS" -eq 0 ] || [ "$SHARDS" -ge 2 ]; } || { echo "submit.sh: --shards needs a number >= 2, got $SHARDS" >&2; exit 2; }
[ "$CHECKS" -eq 0 ] || [ "$SHARDS" -eq 0 ] || { echo "submit.sh: --checks-job and --shards do not go together: the vectors stage needs every paper in one job" >&2; exit 2; }
[ -z "$AFTER" ] || [[ "$AFTER" =~ ^[0-9]+(:[0-9]+)*$ ]] || { echo "submit.sh: --after needs job ids joined by ':', got $AFTER" >&2; exit 2; }
[ "$PACK" -eq 0 ] || [ "$SHARDS" -ge 2 ] || { echo "submit.sh: --pack needs --shards N: it puts the N shards of a run into one job with N GPUs" >&2; exit 2; }
GPUS=1; [ "$PACK" -eq 0 ] || GPUS=$SHARDS    # GPUs per job: one, or one per shard of a packed job
# The shards this submission queues (all N, or --only-shards) and whether it queues the merge (all N, or --merge-after)
SHARD_LIST=(); MERGE=1
[ "$SHARDS" -lt 2 ] || SHARD_LIST=($(seq 1 "$SHARDS"))
if [ -n "$ONLY" ]; then
  [ "$SHARDS" -ge 2 ] || { echo "submit.sh: --only-shards needs --shards N: it picks shards of the N" >&2; exit 2; }
  [[ "$ONLY" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "submit.sh: --only-shards needs shard numbers joined by ',', got $ONLY" >&2; exit 2; }
  SHARD_LIST=()
  for K in ${ONLY//,/ }; do
    [ "$K" -ge 1 ] && [ "$K" -le "$SHARDS" ] || { echo "submit.sh: --only-shards $ONLY: shard $K is not one of 1..$SHARDS" >&2; exit 2; }
    [[ " ${SHARD_LIST[*]} " != *" $K "* ]] || { echo "submit.sh: --only-shards $ONLY names shard $K twice" >&2; exit 2; }
    SHARD_LIST+=("$K")
  done
  [ "${#SHARD_LIST[@]}" -eq "$SHARDS" ] || [ -n "$MERGE_AFTER" ] || MERGE=0
  if [ "$PACK" -eq 1 ]; then          # one job with a GPU per listed shard
    [ "${#SHARD_LIST[@]}" -ge 2 ] || { echo "submit.sh: --pack --only-shards needs at least 2 shards (one shard is a plain job: leave out --pack)" >&2; exit 2; }
    GPUS=${#SHARD_LIST[@]}
  fi
fi
[ -z "$MERGE_AFTER" ] || [ -n "$ONLY" ] || { echo "submit.sh: --merge-after goes with --only-shards (a full --shards N submission's merge waits for its own N shards)" >&2; exit 2; }
[ -z "$MERGE_AFTER" ] || [[ "$MERGE_AFTER" =~ ^[0-9]+(:[0-9]+)*$ ]] || { echo "submit.sh: --merge-after needs job ids joined by ':', got $MERGE_AFTER" >&2; exit 2; }
[ "$MERGE" = 1 ] || BACKUP=0     # the backup waits for the merge: none without it
[ -z "$MEM" ] || [[ "$MEM" =~ ^[0-9]+[KMGTkmgt]?$ ]] || { echo "submit.sh: --mem needs a size sbatch takes, such as 64G, got $MEM" >&2; exit 2; }
[ -z "$RUN_DATE" ] || [[ "$RUN_DATE" =~ ^20[0-9]{2}-[01][0-9]-[0-3][0-9]$ ]] || { echo "submit.sh: --run-date needs YYYY-MM-DD, got $RUN_DATE" >&2; exit 2; }
MAX_HOURS=""
for p in $ELM_GPU_PARTITIONS; do [ "${p%%:*}" != "${PARTITION_ASKED:-$PARTITION}" ] || MAX_HOURS=${p#*:}; done
[ -n "$MAX_HOURS" ] || { echo "submit.sh: --partition must be $(for p in $ELM_GPU_PARTITIONS; do printf '%s\n' "${p%%:*}"; done | paste -sd ' ' - | sed 's/ / or /g'), got $PARTITION_ASKED" >&2; exit 2; }
[ -z "$PARTITION_ASKED" ] || [ "$GPU" != none ] || { echo "submit.sh: --partition picks a GPU partition; --gpu none runs on partition $ELM_CPU_PARTITION" >&2; exit 2; }
[ -z "$PARTITION_ASKED" ] || PARTITION="$PARTITION_ASKED"
[ -z "$CARD_PARTITIONS" ] || [[ " $CARD_PARTITIONS " == *" $PARTITION "* ]] || { echo "submit.sh: --partition $PARTITION holds no $GPU cards on $ELM_PLATFORM; --gpu $GPU takes $(echo $CARD_PARTITIONS | sed 's/ / or /g')" >&2; exit 2; }
# Over the partition's limit Slurm accepts the job but keeps it pending for ever: refuse it here.
[ "$HOURS" -le "$MAX_HOURS" ] || { echo "submit.sh: --hours $HOURS: partition $PARTITION allows at most $MAX_HOURS hours per job; use --chain N for longer work" >&2; exit 2; }
case "$GPU" in
  none) GPU_ARGS=($ELM_CPU_ARGS); PARTITION=$ELM_CPU_PARTITION     # Delta: one A40 (its account takes GPU jobs only)
        [ "$CHECKS" -eq 0 ] || { echo "submit.sh: --checks-job splits a GPU job from its CPU tail; with --gpu none there is no GPU job" >&2; exit 2; }
        [ "$PACK" -eq 0 ] || { echo "submit.sh: --pack runs N shards on the N GPUs of one job; with --gpu none there is no GPU" >&2; exit 2; } ;;
  *) GPU_ARGS=($(elm_gpu_args "$GPU" "$GPUS")) || { echo "submit.sh: --gpu must be $(echo $ELM_GPU_CARDS | sed 's/ /, /g') or none on $ELM_PLATFORM, got $GPU" >&2; exit 2; } ;;
esac
if [ "$HQ" = 1 ]; then
  [ "$GPU" != none ] || { echo "submit.sh: --gpu none does not go with --hq: its workers hold cards; a CPU job goes through sbatch (--gpu none without --hq)" >&2; exit 2; }
  if [ -z "$POOL" ]; then          # a card's workers outside the pools declare its vram (elm_hq_vram)
    VRAM=$(elm_hq_vram "$GPU") || { echo "submit.sh: --hq: no HyperQueue workers on card $GPU on $ELM_PLATFORM (elm_hq_vram)$(for p in ${ELM_HQ_POOLS:-}; do [ "${p#*:}" != "$GPU" ] || printf '; --pool %s holds it' "${p%%:*}"; done)" >&2; exit 2; }
    VRAM=$((HQ_GPUS * VRAM))       # --gpus N: N cards' memory
    HQ_CARD=(--resource "vram=$VRAM"); HQ_WHERE="a worker with at least $VRAM GiB"
  else                             # a pool's workers: the resource pool<P>, no vram (the pool's queue is one card type)
    POOL_CARD=""; for p in ${ELM_HQ_POOLS:-}; do [ "${p%%:*}" != "$POOL" ] || POOL_CARD=${p#*:}; done
    [ -n "$POOL_CARD" ] || { echo "submit.sh: --pool must be one of the platform's HyperQueue pools ($(for p in ${ELM_HQ_POOLS:-}; do printf '%s ' "${p%%:*}"; done | sed 's/ $//'; [ -n "${ELM_HQ_POOLS:-}" ] || printf none)), got $POOL" >&2; exit 2; }
    [ "$GPU" = "$POOL_CARD" ] || { echo "submit.sh: --pool $POOL holds $POOL_CARD cards, and the job asks for --gpu $GPU" >&2; exit 2; }
    HQ_CARD=(--resource "pool$POOL=1"); HQ_WHERE="pool $POOL only"
  fi
fi
for arg in "$@"; do
  case "$arg" in
    --shard|--shard=*|--merge-shards|--merge-shards=*)
      [ "$SHARDS" -eq 0 ] || { echo "submit.sh: --shards N adds --shard K/N and --merge-shards N itself: leave them out of the script's arguments" >&2; exit 2; } ;;
    --no-checks|--checks-only)
      [ "$CHECKS" -eq 0 ] || { echo "submit.sh: --checks-job adds --no-checks and --checks-only itself: leave them out of the script's arguments" >&2; exit 2; } ;;
  esac
done

[ -f "$PROJECT/$SCRIPT" ] || { echo "submit.sh: no such script in the project: $SCRIPT" >&2; exit 2; }
mkdir -p "$ELM_LOGS"
if [ "$GPU" != none ]; then          # every task of a chain is a job for the QOS limit (env.sh ELM_GPU_MAX_SUBMIT)
  N_TASKS=$(( (SHARDS >= 2 && PACK == 0 ? ${#SHARD_LIST[@]} : 1) * CHAIN ))     # a packed job is one job: its chain's tasks only
  [ "$N_TASKS" -le "$ELM_GPU_MAX_SUBMIT" ] || { echo "submit.sh: $N_TASKS GPU tasks (shards x chain; a packed job: its chain) exceed partition gpu's limit of $ELM_GPU_MAX_SUBMIT submitted jobs per user (env.sh ELM_GPU_MAX_SUBMIT): fewer shards or a shorter chain, and submit the rest when they end" >&2; exit 2; }
  [ "$GPUS" -le "$ELM_GPU_MAX_PER_JOB" ] || { echo "submit.sh: --pack asks for $GPUS GPUs in one job, but partition gpu's QOS allows $ELM_GPU_MAX_PER_JOB GPU per job (env.sh ELM_GPU_MAX_PER_JOB; sacctmgr MaxTRES gres/gpu=1): Slurm would keep it pending for ever (reason QOSMaxGRESPerJob, 2026-10-18); submit the shards without --pack" >&2; exit 2; }
  [ "$GPUS" -le "$ELM_GPU_MAX_GPUS" ] || { echo "submit.sh: --pack with $SHARDS shards asks for $GPUS GPUs in one job, above partition gpu's limit of $ELM_GPU_MAX_GPUS GPUs per user (env.sh ELM_GPU_MAX_GPUS): Slurm would never start it; use --shards $ELM_GPU_MAX_GPUS or fewer" >&2; exit 2; }
fi
# The platform's hour budget (Delta; Explorer has none): the GPU tasks, and the CPU jobs this submission adds at their
# time limits below (a --gpu none job: its hours; a merge: 2 h, or a task's hours for chains; a checks job and a
# backup: 2 h each). Each as CARD HOURS GPUS; cpu is the platform's CPU job (Delta: one A40).
CPU_HOURS=0
[ "$GPU" != none ] || CPU_HOURS=$HOURS
[ "$SHARDS" -lt 2 ] || [ "$MERGE" = 0 ] || CPU_HOURS=$((CPU_HOURS + (CHAIN > 1 ? HOURS : 2)))
[ "$CHECKS" -eq 0 ] || CPU_HOURS=$((CPU_HOURS + 2))
[ "$BACKUP" != 1 ] || [ "$GPU" = none ] || CPU_HOURS=$((CPU_HOURS + 2))
BUDGET=(cpu "$CPU_HOURS" 1)
[ "$GPU" = none ] || BUDGET=("$GPU" "$HOURS" "$((GPUS * N_TASKS))" "${BUDGET[@]}")
elm_check_budget "${BUDGET[@]}" || exit 2
if [ "$PACK" -eq 1 ]; then           # N processes in one job: N times job.sh's own RAM (unless --mem) and CPUs (its #SBATCH lines)
  JOB_MEM=$(sed -nE 's/^#SBATCH --mem=([0-9]+)G$/\1/p' "$PROJECT/scripts/cluster/job.sh")
  JOB_CPUS=$(sed -nE 's/^#SBATCH --cpus-per-task=([0-9]+)$/\1/p' "$PROJECT/scripts/cluster/job.sh")
  [ -n "$JOB_MEM" ] && [ -n "$JOB_CPUS" ] || { echo "submit.sh: cannot read job.sh's #SBATCH --mem=<n>G and --cpus-per-task=<n>" >&2; exit 2; }
  [ -n "$MEM" ] || MEM="$((GPUS * JOB_MEM))G"
  PACK_CPUS=$((GPUS * JOB_CPUS))
fi
# The job's experiment (experiments.txt, as the pulled commit holds it): none for CAA's scripts (scripts/...); the
# folder of <name>/scripts/...; for core/scripts/... (push, backup, fetch of one experiment's data/) its --experiment
# argument. Anything else names no registered folder and is refused.
job_experiment() {
  local script=${1#./} e=""; shift
  case "$script" in
    scripts/*) return 0 ;;
    core/scripts/*) while [ $# -gt 0 ]; do case "$1" in --experiment) e=${2:-}; shift ;; --experiment=*) e=${1#*=} ;; esac; shift; done
                    [ -n "$e" ] || { echo "submit.sh: $script acts on one experiment's data/: give it --experiment <name>" >&2; return 2; } ;;
    *) e=${script%%/*} ;;
  esac
  case " $ELM_EXPERIMENTS " in
    *" $e "*) echo "$e" ;;
    *) echo "submit.sh: $e is not an experiment folder of experiments.txt (registered: ${ELM_EXPERIMENTS:-none}), and $script is not one of CAA's scripts/" >&2; return 2 ;;
  esac
}
EXP=$(job_experiment "$SCRIPT" "$@") || exit 2
PREFIX="core/"; [ -z "$EXP" ] || PREFIX="core/|$EXP/"
[ -n "$NAME" ] || NAME=$(echo "$SCRIPT" | sed -E "s#^(\./)?(${PREFIX})?scripts/##; s#\.py\$##; s#/#_#g")

refuse_changed_code
COMMIT=$(git -C "$PROJECT" log -1 --format=%H -- $(elm_job_code_paths "$EXP"))   # the job's last code commit: on GitHub, never rebased
HEAD_COMMIT=$(git -C "$PROJECT" rev-parse HEAD)   # what the job's snapshot holds: this code, and the docs as they are now
mkdir -p "$ELM_JOBS"

# The job works in $ELM_JOBS, not in the clone (squeue's working folder): a sync then knows it is not a job of the
# old kind that runs the clone's own code (common/git/publish.py our_jobs).
[ -n "$RUN_DATE" ] || RUN_DATE=$(date +%F)
EXPORT="ALL,ELM_PROJECT=$PROJECT,ELM_JOBS=$ELM_JOBS,ELM_RUN_DATE=$RUN_DATE,ELM_COMMIT=$COMMIT,ELM_HEAD=$HEAD_COMMIT"
[ -z "$EXP" ] || EXPORT+=",ELM_EXPERIMENT=$EXP"   # job.sh: shared_core and the experiment from the snapshot, results in <EXP>/data/
COMMON=(--job-name="$NAME" --account="$ELM_ACCOUNT" --chdir="$ELM_JOBS")
[ "$MAIL" = 0 ] || COMMON+=(--mail-type=END,FAIL --mail-user="$USER@northeastern.edu")
GPU_EXPORT="$EXPORT,ELM_GPU=$GPU"
if [ "$HQ" = 1 ]; then
  # One task on HyperQueue's list: job.sh with the variables sbatch --export would hand it (no value holds a comma),
  # the platform, and the key that names its snapshot, list of runs and log through every start (job.sh ELM_JOB_KEY).
  # It asks for one card (--gpus N: N) and for that many cards' memory, so only a worker with as much takes it. The key ends with this
  # submission's process id: two tasks of one name put on the list in the same second must not share a snapshot.
  KEY="hq_$(date +%Y%m%d-%H%M%S)_${NAME}_$$"
  # The task runs its own copy of job.sh, taken now, at every start (as Slurm runs the copy sbatch stored): a pull
  # into the clone while the task waits or between two of its starts never changes the file it runs.
  JOB_COPY="$ELM_LOGS/job_$KEY.sh"
  IFS=, read -r -a PAIRS <<< "${GPU_EXPORT#ALL,}"
  PAIRS+=("ELM_PLATFORM=$ELM_PLATFORM" "ELM_JOB_KEY=$KEY")
  [ "$BACKUP" != 1 ] || PAIRS+=("ELM_BACKUP=1")
  HQ_ENV=(); for pair in "${PAIRS[@]}"; do HQ_ENV+=(--env "$pair"); done
  HQ_CMD=("$ELM_HQ" submit --name "$NAME" --priority "$PRIORITY" --time-request "${MIN_MINUTES}m" --crash-limit "$CRASH_LIMIT"
          --resource "gpus/nvidia=$HQ_GPUS" "${HQ_CARD[@]}" --cwd "$ELM_JOBS" --stdout "$ELM_LOGS/${NAME}_${KEY}_%{INSTANCE_ID}.log"
          --stderr none "${HQ_ENV[@]}" -- bash "$JOB_COPY" "$SCRIPT" "$@")
  if [ "$DRY" = 1 ]; then
    shown=$(printf '%q ' "${HQ_CMD[@]}"); echo "${shown% }"
    exit 0
  fi
  cp "$PROJECT/scripts/cluster/job.sh" "$JOB_COPY"
  OUT=$("${HQ_CMD[@]}") || { rm -f "$JOB_COPY"; echo "submit.sh: hq submit failed (above): nothing was put on the list. Is the server running (tmux session hq; docs/cluster_explorer.md d)?" >&2; exit 1; }
  echo "$OUT"
  echo "code: ${COMMIT:0:7} (snapshot of ${HEAD_COMMIT:0:7} in $ELM_JOBS/$KEY) | gpu: $GPU$([ "$HQ_GPUS" = 1 ] || echo " x $HQ_GPUS") ($HQ_WHERE) | priority: $PRIORITY | needs $MIN_MINUTES min left | log: $ELM_LOGS/${NAME}_${KEY}_<start>.log | backup: $([ "$BACKUP" = 1 ] && echo "at the end of the task" || echo none) | results reach GitHub at the end of the task or with the next submit.sh"
  exit 0
fi
GPU_JOB=(--partition="$PARTITION" "${GPU_ARGS[@]}" --time="$HOURS:00:00")
[ -z "$AFTER" ] || GPU_JOB+=(--dependency="afterok:$AFTER" --kill-on-invalid-dep=yes)   # the job's own jobs wait; a merge or checks job waits for them
[ -z "$MEM" ] || GPU_JOB+=(--mem="$MEM")        # else job.sh's own #SBATCH --mem=48G (a packed job: N x 48G, above)
[ "$PACK" -eq 0 ] || { GPU_JOB+=(--cpus-per-task="$PACK_CPUS"); GPU_EXPORT+=",ELM_PACK=$GPUS"; }
[ "$PACK" -eq 0 ] || [ -z "$ONLY" ] || GPU_EXPORT+=",ELM_PACK_SHARDS=$(IFS=:; echo "${SHARD_LIST[*]}"),ELM_PACK_OF=$SHARDS"   # its shards K of N
GPU_JOB+=("${COMMON[@]}" --export="$GPU_EXPORT")
# The options of one GPU job (a single job, a chain, a packed shard job): its log is <name>_<jobid>.log
ARGS=("${GPU_JOB[@]}")
if [ "$CHAIN" -gt 1 ]; then
  ARGS+=(--array="1-$CHAIN%1" --output="$ELM_LOGS/%x_%A_%a.log")
else
  ARGS+=(--output="$ELM_LOGS/%x_%j.log")
fi

# submit CMD...: run it, or print it with --dry-run; the job id Slurm answers goes to JOB_ID ("dry" without one).
# A failed sbatch after others went through cancels those (a sharded run without its merge, or half its shards,
# would run on unseen): nothing of a refused submission stays queued.
SUBMITTED=()
undo() {
  [ "${#SUBMITTED[@]}" -eq 0 ] || { scancel "${SUBMITTED[@]}" || true; echo "submit.sh: cancelled the jobs already submitted: ${SUBMITTED[*]}" >&2; }
  exit 1
}
submit() {
  if [ "$DRY" = 1 ]; then
    local shown
    shown=$(printf '%q ' "$@")
    echo "${shown% }"
    JOB_ID=dry
  else
    OUT=$("$@") || { echo "submit.sh: sbatch failed (above)" >&2; undo; }
    echo "$OUT"
    JOB_ID=$(echo "$OUT" | sed -nE 's/.*Submitted batch job ([0-9]+).*/\1/p')
    [ -n "$JOB_ID" ] || { echo "submit.sh: sbatch gave no job id: $OUT" >&2; undo; }
    SUBMITTED+=("$JOB_ID")
  fi
}

# backup_after ID: the backup job that waits for job ID to end (any outcome) and backs up the complete runs ID listed.
# Not through submit(): a backup job that cannot be queued must not cancel the experiment, only be reported.
BACKUP_NOTE=""
backup_after() {
  [ "$BACKUP" = 1 ] && [ "$GPU" != none ] || return 0
  # CAA's runs go to scripts/offsite/backup.py, an experiment's to core/scripts/backup.py (its <name>/data/ only)
  local backup=(scripts/offsite/backup.py)
  [ -z "$EXP" ] || backup=(core/scripts/backup.py --experiment "$EXP")
  local cmd=(sbatch --partition="$ELM_CPU_PARTITION" $ELM_CPU_ARGS --time=02:00:00 --cpus-per-task=2 --mem=8G --job-name="${NAME}_backup"
             --account="$ELM_ACCOUNT" --chdir="$ELM_JOBS" --export="$EXPORT,ELM_GPU=none" --dependency="afterany:$1"
             --output="$ELM_LOGS/${NAME}_backup_%j.log" "$PROJECT/scripts/cluster/job.sh" "${backup[@]}"
             --runs-file "$ELM_LOGS/runs_$1.txt")
  if [ "$DRY" = 1 ]; then
    local shown; shown=$(printf '%q ' "${cmd[@]}"); echo "${shown% }"
  elif OUT=$("${cmd[@]}"); then
    echo "$OUT"
    BACKUP_NOTE=" | backup: $(echo "$OUT" | sed -nE 's/.*Submitted batch job ([0-9]+).*/\1/p') after $1 (log $ELM_LOGS/${NAME}_backup_<jobid>.log)"
  else
    echo "submit.sh: the backup job could not be queued (above); the experiment stays queued: back it up by hand (docs/offsite_data.md)" >&2
  fi
}

if [ "$SHARDS" -ge 2 ]; then
  # N GPU jobs at once (no dependency between them), or with --pack ONE job with N GPUs (ELM_PACK=N: job.sh runs the
  # N shard commands in it, each with --shard K/N on its own GPU); then the merge: a CPU job on partition short that
  # starts only when every shard ended well (afterok; a failed shard leaves it pending with an unsatisfiable
  # dependency, which --kill-on-invalid-dep removes). It runs the same code snapshot commit and publishes the merged run.
  IDS=()
  if [ "$PACK" -eq 1 ]; then
    submit sbatch "${ARGS[@]}" "$PROJECT/scripts/cluster/job.sh" "$SCRIPT" "$@"
    IDS+=("$JOB_ID")
  else
    for K in "${SHARD_LIST[@]}"; do
      if [ "$CHAIN" -gt 1 ]; then    # shard K as a chain of CHAIN tasks, one after the other, each resuming the shard run
        submit sbatch "${GPU_JOB[@]}" --array="1-$CHAIN%1" --output="$ELM_LOGS/${NAME}_shard${K}_%A_%a.log" "$PROJECT/scripts/cluster/job.sh" "$SCRIPT" "$@" --shard "$K/$SHARDS"
      else
        submit sbatch "${GPU_JOB[@]}" --output="$ELM_LOGS/${NAME}_shard${K}_%j.log" "$PROJECT/scripts/cluster/job.sh" "$SCRIPT" "$@" --shard "$K/$SHARDS"
      fi
      IDS+=("$JOB_ID")
    done
  fi
  if [ "$MERGE" = 0 ]; then
    [ "$DRY" = 1 ] || echo "code: ${COMMIT:0:7} (snapshot of ${HEAD_COMMIT:0:7} in $ELM_JOBS/<jobid>) | gpu: $GPU | shards ${SHARD_LIST[*]} of $SHARDS: ${IDS[*]}$([ "$CHAIN" -gt 1 ] && echo " (each a chain of $CHAIN tasks)") (logs $ELM_LOGS/${NAME}_shard<K>_<jobid>.log) | merge: none, no backup (--only-shards without --merge-after): the last shards' submission gives --merge-after $(IFS=:; echo "${IDS[*]}")"
    exit 0
  fi
  # a chain's waiting tasks are cancelled when its run is complete (job.sh), so afterok would never hold for it
  if [ "$CHAIN" -gt 1 ]; then DEP=$(IFS=:; echo "afterany:${IDS[*]}"); else DEP=$(IFS=:; echo "afterok:${IDS[*]}"); fi
  [ -z "$MERGE_AFTER" ] || DEP+=",afterany:$MERGE_AFTER"     # Slurm: every listed dependency must hold
  # the merge reads every row several times as a stream (a full-design steer run: about 17 million rows): chains get
  # the shards' time limit, a one-job shard run 2 hours
  MERGE_TIME=$([ "$CHAIN" -gt 1 ] && printf '%02d:00:00' "$HOURS" || echo 02:00:00)
  submit sbatch --partition="$ELM_CPU_PARTITION" $ELM_CPU_ARGS --time="$MERGE_TIME" --cpus-per-task=2 --mem=16G "${COMMON[@]}" --export="$EXPORT,ELM_GPU=none" \
    --dependency="$DEP" --kill-on-invalid-dep=yes --output="$ELM_LOGS/${NAME}_merge_%j.log" \
    "$PROJECT/scripts/cluster/job.sh" "$SCRIPT" "$@" --merge-shards "$SHARDS"
  MERGE_ID=$JOB_ID
  backup_after "$MERGE_ID"
  JOB_ID=$MERGE_ID
  [ "$DRY" = 1 ] || [ "$PACK" -eq 1 ] || echo "code: ${COMMIT:0:7} (snapshot of ${HEAD_COMMIT:0:7} in $ELM_JOBS/<jobid>) | gpu: $GPU | shards: ${IDS[*]}$([ "$CHAIN" -gt 1 ] && echo " (each a chain of $CHAIN tasks)") (logs $ELM_LOGS/${NAME}_shard<K>_<jobid>.log) | merge: $JOB_ID after all of them${MERGE_AFTER:+ and $MERGE_AFTER} ($ELM_LOGS/${NAME}_merge_$JOB_ID.log)$BACKUP_NOTE | results reach GitHub at the end of each job or with the next submit.sh"
  [ "$DRY" = 1 ] || [ "$PACK" -eq 0 ] || echo "code: ${COMMIT:0:7} (snapshot of ${HEAD_COMMIT:0:7} in $ELM_JOBS/<jobid>) | gpu: $GPU x $GPUS | mem: $MEM | packed shards: ${IDS[*]}, one job$([ "$CHAIN" -gt 1 ] && echo " (a chain of $CHAIN tasks)") running $GPUS shards at once (log $ELM_LOGS/${NAME}_<jobid>.log, each shard's $ELM_LOGS/${NAME}_shard<K>_<jobid>.log) | merge: $JOB_ID after it ($ELM_LOGS/${NAME}_merge_$JOB_ID.log)$BACKUP_NOTE | results reach GitHub at the end of each job or with the next submit.sh"
  exit 0
fi

if [ "$CHECKS" -eq 1 ]; then
  # The GPU job stops before the checks; the CPU job (partition short, no GPU) waits for it to end well (afterok: a
  # chain's last task) and finishes the run from the same code snapshot commit. A later task of a chain finds nothing
  # left for the model and ends within a minute without loading one (vectors/pipeline.model_work).
  submit sbatch "${ARGS[@]}" "$PROJECT/scripts/cluster/job.sh" "$SCRIPT" "$@" --no-checks
  GPU_ID=$JOB_ID
  submit sbatch --partition="$ELM_CPU_PARTITION" $ELM_CPU_ARGS --time=02:00:00 --cpus-per-task=4 --mem=16G "${COMMON[@]}" --export="$EXPORT,ELM_GPU=none" \
    --dependency="afterok:$GPU_ID" --kill-on-invalid-dep=yes --output="$ELM_LOGS/${NAME}_checks_%j.log" \
    "$PROJECT/scripts/cluster/job.sh" "$SCRIPT" "$@" --checks-only
  CHECKS_ID=$JOB_ID
  backup_after "$CHECKS_ID"
  JOB_ID=$CHECKS_ID
  [ "$DRY" = 1 ] || echo "code: ${COMMIT:0:7} (snapshot of ${HEAD_COMMIT:0:7} in $ELM_JOBS/<jobid>) | gpu: $GPU${MEM:+ | mem: $MEM} | gpu job: $GPU_ID (log $ELM_LOGS/${NAME}_$GPU_ID.log) | checks: $JOB_ID after it ($ELM_LOGS/${NAME}_checks_$JOB_ID.log)$BACKUP_NOTE | results reach GitHub at the end of the checks job or with the next submit.sh"
  exit 0
fi
submit sbatch "${ARGS[@]}" "$PROJECT/scripts/cluster/job.sh" "$SCRIPT" "$@"
MAIN_ID=$JOB_ID
backup_after "$MAIN_ID"     # a chain: its array id, so the backup waits for every task
[ "$DRY" = 1 ] || echo "code: ${COMMIT:0:7} (snapshot of ${HEAD_COMMIT:0:7} in $ELM_JOBS/<jobid>) | gpu: $GPU${MEM:+ | mem: $MEM} | log: $ELM_LOGS/${NAME}_<jobid>.log$BACKUP_NOTE | results reach GitHub at the end of the job or with the next submit.sh"
