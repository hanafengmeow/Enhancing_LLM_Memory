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
# The H200 partition only (8 nodes of 8 H200, 141 GB: one card holds Qwen3-32B). gpuA100x8 (80 GB A100) would hold it
# too; its charge factor is not checked, so it is not offered. Partitions allow 48 h (sinfo, 2026-10-28).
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
elm_gpu_args() {
  case "$1" in
    h200) echo "--gpus-per-node=$2 --constraint=projects" ;;   # the partition decides the card
    *) return 1 ;;
  esac
}
# Delta charges the allocation per GPU hour used, times the partition's factor (H200 3.0, A40 0.5; the A40 factor seen
# on 4 test jobs, billing=500 per GPU, 2026-10-28). Refuse a submission whose hours asked could exceed the balance:
# CARD HOURS GPUS (GPUs x tasks). `accounts` prints whole hours, rounded down. ELM_SKIP_BUDGET_CHECK=1 skips it
# (when `accounts` itself fails), and says so.
elm_check_budget() {
  local factor need balance
  case "$1" in h200) factor=3.0 ;; *) echo "submit.sh: no charge factor for card $1 on Delta" >&2; return 1 ;; esac
  need=$(awk -v h="$2" -v g="$3" -v f="$factor" 'BEGIN { printf "%.1f", h * g * f }')
  if [ "${ELM_SKIP_BUDGET_CHECK:-0}" = 1 ]; then
    echo "submit.sh: budget check skipped (ELM_SKIP_BUDGET_CHECK=1); up to $need of $ELM_ACCOUNT's hours asked" >&2
    return 0
  fi
  balance=$(accounts 2>/dev/null | awk -v a="$ELM_ACCOUNT" '$1 == a { print $2 }')
  [[ "$balance" =~ ^[0-9]+(\.[0-9]+)?$ ]] || {
    echo "submit.sh: cannot read $ELM_ACCOUNT's balance from \`accounts\`; check it by hand, then ELM_SKIP_BUDGET_CHECK=1" >&2
    return 1; }
  awk -v n="$need" -v b="$balance" 'BEGIN { exit !(n <= b) }' || {
    echo "submit.sh: up to $need of $ELM_ACCOUNT's hours asked ($2 h x $3 GPUs x $factor for $1), above its balance of $balance: fewer hours, shards or tasks" >&2
    return 1; }
}
