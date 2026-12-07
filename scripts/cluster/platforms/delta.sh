# NCSA Delta (the PI's ACCESS allocation; docs/cluster_delta.md is not written yet, the setup is in the Google Doc
# "Delta Set up" and docs/sessions/gpu-jobs/track.md): what scripts/cluster/ needs to know about it, the same names as
# explorer.sh (its header lists them). Checked by hand on 2026-10-28: job arrays and afterok work; the account is a GPU
# account, so a job that asks for no GPU is refused and the CPU jobs ask for one A40; every job asks for
# --constraint=projects (nodes that mount /projects, where ELM_STORE is).
export ELM_ACCOUNT=${ELM_ACCOUNT:-bjkt-delta-gpu}
# /projects/bjkt is shared by the allocation's members: our folder is mode 700 (user, 2026-10-28: the others must not
# see the code; the clone, logs and snapshots are in home, /u/$USER, which only its owner reads)
export ELM_STORE=${ELM_STORE:-/projects/bjkt/$USER}
export ELM_CONDA_MODULE=miniforge3-python
# The H200 partition only (8 nodes of 8 H200, 141 GB: one card holds Qwen3-32B; nvidia-smi in job 23314380: 143,771
# MiB). The A100 partitions are not offered: their cards' memory and charge factors are not checked (gpuA100x4's A100
# are 40 GB, which cannot hold the model). Partitions allow 48 h (sinfo, 2026-10-28).
export ELM_GPU_PARTITION=gpuH200x8
export ELM_GPU_PARTITIONS="gpuH200x8:48"
# The CPU jobs (a merge, a backup, sync.sh, --gpu none) on one A40, the cheapest card (charge 0.5 an hour)
export ELM_CPU_PARTITION=gpuA40x4
export ELM_CPU_ARGS="--gpus-per-node=1 --constraint=projects"
# sacctmgr lists no per-user limit for the account (2026-10-28); the allocation's hours are the limit (elm_check_budget).
# These are our own caps, so a mistyped --shards or --chain cannot fill the queue.
export ELM_GPU_MAX_SUBMIT=${ELM_GPU_MAX_SUBMIT:-8}
export ELM_GPU_MAX_GPUS=${ELM_GPU_MAX_GPUS:-4}
export ELM_GPU_MAX_PER_JOB=${ELM_GPU_MAX_PER_JOB:-1}
export ELM_GPU_CARDS="h200"
elm_gpu_args() {
  case "$1" in
    h200) echo "--gpus-per-node=$2 --constraint=projects" ;;   # the partition decides the card
    *) return 1 ;;
  esac
}
export ELM_CAA_INDEX=rebuild      # as on Explorer (a Delta clone may hold CAA's runs)
# No HyperQueue here: Delta charges every GPU hour, so each job is submitted by hand (submit.sh --hq is refused).
export ELM_HQ=""
export ELM_HQ_POOLS=""
elm_hq_vram() { return 1; }
# Delta charges the allocation per GPU hour used, times the partition's factor (H200 3.0; A40 0.5, seen on 4 test jobs,
# billing=500 per GPU, 2026-10-28). Refuse a submission whose jobs could use more than the balance, each at its time
# limit: CARD HOURS GPUS, repeated (cpu: a CPU job, on one A40). `accounts` prints whole hours, rounded down.
# ELM_SKIP_BUDGET_CHECK=1 skips it (when `accounts` itself fails), and says so.
elm_check_budget() {
  local need=0 parts="" factor balance
  while [ $# -ge 3 ]; do
    case "$1" in h200) factor=3.0 ;; cpu) factor=0.5 ;; *) echo "submit.sh: no charge factor for card $1 on Delta" >&2; return 1 ;; esac
    need=$(awk -v n="$need" -v h="$2" -v g="$3" -v f="$factor" 'BEGIN { printf "%.1f", n + h * g * f }')
    [ "$2" = 0 ] || parts="$parts${parts:+ + }$2 h x $3 x $factor ($1)"
    shift 3
  done
  if [ "${ELM_SKIP_BUDGET_CHECK:-0}" = 1 ]; then
    echo "submit.sh: budget check skipped (ELM_SKIP_BUDGET_CHECK=1); up to $need of $ELM_ACCOUNT's hours asked" >&2
    return 0
  fi
  balance=$(accounts 2>/dev/null | awk -v a="$ELM_ACCOUNT" '$1 == a { print $2 }')
  [[ "$balance" =~ ^[0-9]+(\.[0-9]+)?$ ]] || {
    echo "submit.sh: cannot read $ELM_ACCOUNT's balance from \`accounts\`; check it by hand, then ELM_SKIP_BUDGET_CHECK=1" >&2
    return 1; }
  awk -v n="$need" -v b="$balance" 'BEGIN { exit !(n <= b) }' || {
    echo "submit.sh: up to $need of $ELM_ACCOUNT's hours asked ($parts), above its balance of $balance: fewer hours, shards or tasks" >&2
    return 1; }
}
