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
# RTX PRO 6000 (96 GB: one card holds Qwen3-32B in bf16, about 65 GB; not Qwen2.5-72B), 8 a node, 17 nodes, gres
# gpu:rtx_pro_6000 (sinfo, sacctmgr, 2026-12-09): rtx-batch up to 24 h (QOS rtx-batch: 32 GPUs per user), rtx-devel up
# to 4 h (2 GPUs per user). Each card sits on its own partitions: elm_card_partitions names them, the first the default.
export ELM_GPU_PARTITION=b200-batch
# The partition names are written twice, here with their hours and in elm_card_partitions: change both together.
export ELM_GPU_PARTITIONS="b200-batch:24 b200-fullnode:24 b200-devel:4 rtx-batch:24 rtx-devel:4"
elm_card_partitions() {
  case "$1" in
    b200) echo "b200-batch b200-fullnode b200-devel" ;;
    rtx6000) echo "rtx-batch rtx-devel" ;;
    *) return 1 ;;
  esac
}
export ELM_CPU_PARTITION=cpu
export ELM_CPU_ARGS=""
# Our own caps (the QOS allows 32 GPUs a job on b200-batch): at most 8 GPU jobs submitted at once (ELM_GPU_MAX_SUBMIT),
# and at most 8 GPUs in one job (ELM_GPU_MAX_PER_JOB, and ELM_GPU_MAX_GPUS, which submit.sh checks per packed job):
# a packed job fills at most one whole node (submit.sh --shards 8 --pack, or --shards 16 --pack --only-shards 1,...,8).
export ELM_GPU_MAX_SUBMIT=${ELM_GPU_MAX_SUBMIT:-8}
export ELM_GPU_MAX_GPUS=${ELM_GPU_MAX_GPUS:-8}
export ELM_GPU_MAX_PER_JOB=${ELM_GPU_MAX_PER_JOB:-8}
export ELM_GPU_CARDS="b200 rtx6000"
elm_gpu_args() {
  case "$1" in
    b200) echo "--gres=gpu:b200:$2" ;;
    rtx6000) echo "--gres=gpu:rtx_pro_6000:$2" ;;
    *) return 1 ;;
  esac
}
# HyperQueue (user, 2026-12-09: "use HyperQueue"): the same static binary as Explorer's (v0.27.0, copied from there,
# sha256 2714bb22... on both), its server in the tmux session hq on the login node (journal ~/hq/journal.bin), started
# with --host 172.23.1.11 --client-port 34646 --worker-port 34647 (the login node's internal address; why: docs/cluster_explorer.md d). A worker
# job waits in Slurm's queue like any job, but the tasks it runs are chosen when it starts, so a long wait for a whole
# node no longer fixes the code (a queued sbatch job runs the command and commit it was submitted with). No allocation queue:
# workers are submitted by hand (sbatch ... hq worker start). A worker on n cards declares --resource
# "gpus/nvidia=[0..n-1]" and "vram=sum(n x 179)"; each task asks for one card and 179 GiB
# (a B200 holds about 180 GB; only the match between the worker's declaration and the task's request matters).
# Pool rtx (2026-12-09: the B200 stays for Qwen2.5-72B): the RTX PRO 6000 workers declare --resource
# "gpus/nvidia=[0..n-1]" and "poolrtx=sum(n)" and no vram, and a task of --gpu rtx6000 --pool rtx asks for one card and
# poolrtx=1 (no "_" in the name: hq v0.27.0 refuses pool_rtx=1, tried on AICR 2026-12-09), so it runs on those workers only and never on a B200's. A B200 task asks for vram, which they lack.
# rtx6000 has no vram here, so --hq --gpu rtx6000 without --pool rtx is refused.
export ELM_HQ=${ELM_HQ-$HOME/bin/hq-v0.27.0/hq}
export ELM_HQ_POOLS="rtx:rtx6000"
elm_hq_vram() {
  case "$1" in
    b200) echo 179 ;;
    *) return 1 ;;
  esac
}
# The project's usage lowers its fairshare; no hour budget is stated (docs.aicr.ai, RC's mails).
elm_check_budget() { return 0; }
