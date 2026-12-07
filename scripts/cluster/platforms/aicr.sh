# AICR, the Massachusetts AI Hub's cluster at MGHPCC (docs.aicr.ai; shared by six universities; the PI's project
# p2026_0141_neu, live since 2026-11-17; ssh aicr from the laptop since 2026-12-07): what scripts/cluster/ needs to know
# about it, the same names as explorer.sh (its header lists them). Read on 2026-12-07 (docs.aicr.ai, scontrol, sacctmgr).
export ELM_ACCOUNT=${ELM_ACCOUNT:-p2026_0141_neu}
# /work/neu/p2026_0141_neu (1 TB, 7-day snapshots, never purged) is the project's group folder, shared with its other
# members: ours is a subfolder of mode 700. The clone, logs and code snapshots are in home (/home/$USER, 100 GiB, private).
# /scratch is purged after 30 days, so nothing lives there.
export ELM_STORE=${ELM_STORE:-/work/neu/p2026_0141_neu/$USER}
export ELM_CONDA_MODULE=miniforge3/25.3.0-3
# B200 (180 GB: one card holds Qwen2.5-72B in bf16, about 145 GB; Qwen3-32B with room to spare), 8 a node.
# b200-batch: up to 24 h, QOS b200-batch 32 GPUs a job; b200-fullnode: whole nodes (GPUs in multiples of 8), up to 24 h,
# PriorityTier 11 against b200-batch's 3, so its jobs are planned first and preempt partition preemptable's jobs; on
# 2026-12-07 sbatch --test-only put a full node 4 days before one b200-batch card. b200-devel: up to 4 h, 2 GPUs per
# user, its own 2 nodes. The job priority is fairshare (weight 1000) and age (10) only: partition and QOS weights 0.
# Partition preemptable is not offered: a preempted job starts again from the beginning, and our shards cannot resume.
export ELM_GPU_PARTITION=b200-batch
export ELM_GPU_PARTITIONS="b200-batch:24 b200-fullnode:24 b200-devel:4"
export ELM_CPU_PARTITION=cpu
export ELM_CPU_ARGS=""
# Our own caps (the QOS allows 32 GPUs a job on b200-batch): one packed full-node job (submit.sh --shards 8 --pack) at most.
export ELM_GPU_MAX_SUBMIT=${ELM_GPU_MAX_SUBMIT:-8}
export ELM_GPU_MAX_GPUS=${ELM_GPU_MAX_GPUS:-8}
export ELM_GPU_MAX_PER_JOB=${ELM_GPU_MAX_PER_JOB:-8}
export ELM_GPU_CARDS="b200"
elm_gpu_args() {
  case "$1" in
    b200) echo "--gres=gpu:b200:$2" ;;
    *) return 1 ;;
  esac
}
# This clone holds none of CAA's runs (root data/runs/ is on Explorer): a rebuilt data/INDEX.md would drop the rows of
# runs only Explorer's clone has (2026-12-07: AICR's sync dropped 8), so its publish keeps the committed copy.
export ELM_CAA_INDEX=keep
# No HyperQueue here (submit.sh --hq is refused).
export ELM_HQ=""
export ELM_HQ_POOLS=""
elm_hq_vram() { return 1; }
# The project's usage lowers its fairshare; no hour budget is stated (docs.aicr.ai, RC's mails).
elm_check_budget() { return 0; }
