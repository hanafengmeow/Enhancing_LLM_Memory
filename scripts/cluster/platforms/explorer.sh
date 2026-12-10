# The Explorer cluster (Northeastern Research Computing; docs/cluster_explorer.md): what scripts/cluster/ needs to know
# about it. env.sh sources the file of $ELM_PLATFORM (explorer when unset; submit.sh --platform sets it, and the jobs
# inherit it through sbatch --export=ALL). Everything else in scripts/cluster/ is the same on every platform. A
# platform file defines exactly these names (NCSA Delta: delta.sh).
#   ELM_ACCOUNT          the Slurm account every job is charged to (the default account is cs5180.202710: never rely on it)
#   ELM_STORE            where the environment envs/elm and the model cache hf_cache live (never purged monthly)
#   ELM_JOBS             optional: where the code snapshots go when not ~/elm_jobs (env.sh's default; AICR: /work)
#   ELM_CONDA_MODULE     the module setup_env.sh loads for conda
#   ELM_GPU_PARTITION    the GPU partition a job runs on by default ...
#   ELM_GPU_PARTITIONS   ... and every GPU partition submit.sh --partition takes, each NAME:MAX_HOURS
#   ELM_CPU_PARTITION    the partition of the CPU jobs: a merge, the checks of a vectors run, a backup, sync.sh, --gpu none
#   ELM_CPU_ARGS         sbatch options every CPU job adds (empty here; Delta: one A40, as its account takes GPU jobs only)
#   ELM_GPU_MAX_SUBMIT, ELM_GPU_MAX_GPUS, ELM_GPU_MAX_PER_JOB   the per-user limits submit.sh refuses beyond
#   ELM_GPU_CARDS        the cards --gpu takes here
#   elm_gpu_args CARD N  prints the sbatch options asking for N cards of CARD (one of ELM_GPU_CARDS); fails for another
#   elm_card_partitions CARD   optional: the GPU partitions that hold CARD, the first its default (AICR: B200 and
#                        RTX PRO 6000 on partitions of their own); without it every partition takes every card
#   elm_check_budget CARD HOURS GPUS [CARD HOURS GPUS ...]   fails, saying why, when a submission's jobs (cpu: the CPU
#                        jobs) could use more hours than the allocation holds
#   ELM_HQ               the HyperQueue program submit.sh --hq calls (empty: no HyperQueue on this platform)
#   ELM_HQ_POOLS         the HyperQueue pools submit.sh --hq --pool takes, each NAME:CARD (empty: none): queues whose
#                        workers declare the resource pool<NAME> (e.g. poolta) and no vram, so only a task of that pool
#                        runs there; NAME is letters and digits only (hq v0.27.0 refuses "_" and "-" in a resource name)
#   elm_hq_vram CARD     the GPU memory in GiB a HyperQueue worker on CARD declares as its resource "vram", and a task
#                        of --gpu CARD asks for; fails for a card HyperQueue has no workers on
export ELM_ACCOUNT=${ELM_ACCOUNT:-cs7980.202710}
export ELM_STORE=${ELM_STORE:-/courses/CS7980.202710/students/$USER}
export ELM_CONDA_MODULE=anaconda3/2024.06
# gpu: up to 8 h; gpu-short: up to 2 h on the same nodes, its QOS has priority 2000 against gpu's 1000 and allows 2
# running jobs and 2 GPUs per user, 8 submitted (sacctmgr, 2026-10-19), so a short job starts sooner.
# gpu-interactive: up to 2 h on the same nodes, its own QOS (priority 2000, 2 running and 4 submitted jobs per user,
# 1 GPU a job; sacctmgr, 2026-11-11), so its jobs run beside gpu-short's 2. Research Computing made it for Open
# OnDemand and interactive sessions (rc.northeastern.edu/partitions); Slurm takes sbatch there, and the user chose to
# use it for batch jobs too (2026-11-12). submit.sh checks ELM_GPU_MAX_SUBMIT (8) only: keep to 4 tasks there by hand.
export ELM_GPU_PARTITION=gpu
export ELM_GPU_PARTITIONS="gpu:8 gpu-short:2 gpu-interactive:2"
export ELM_CPU_PARTITION=short
export ELM_CPU_ARGS=""
# Partition gpu's QOS (sacctmgr show qos, 2026-10-18): at most 8 jobs submitted and 4 running per user, 4 GPUs; every
# task of a job array counts. submit.sh refuses a submission of more GPU tasks than this, and a packed shard job
# (submit.sh --shards N --pack: one job with N GPUs) with more GPUs than ELM_GPU_MAX_GPUS.
export ELM_GPU_MAX_SUBMIT=${ELM_GPU_MAX_SUBMIT:-8}
export ELM_GPU_MAX_GPUS=${ELM_GPU_MAX_GPUS:-4}
# ... and at most 1 GPU per job (MaxTRES gres/gpu=1, checked 2026-10-18 after a packed 4-GPU job stayed pending with
# reason QOSMaxGRESPerJob): submit.sh refuses --pack while this is 1.
export ELM_GPU_MAX_PER_JOB=${ELM_GPU_MAX_PER_JOB:-1}
export ELM_GPU_CARDS="h200 a100"
elm_gpu_args() {
  case "$1" in
    h200) echo "--gres=gpu:h200:$2" ;;
    a100) echo "--gres=gpu:a100:$2 --constraint=a100@80g" ;;   # the 80 GB A100 only: the 40 GB one cannot hold Qwen3-32B
    *) return 1 ;;
  esac
}
# HyperQueue (hq; docs/cluster_explorer.md d, "HyperQueue"): one static binary in the home folder (v0.27.0, its
# tarball's sha256 checked against the GitHub release, 2026-11-12; not a Python package, nothing in ~/.local). Its
# server runs in the tmux session hq on a login node; its allocation queues hold workers on the GPU partitions, each
# declaring the card's memory: a task runs on any worker with at least the memory it asks for, so --gpu a100 takes
# the 80 GB A100 or the H200, whichever comes first, and --gpu h200 the H200 only (user, 2026-11-11: cards may mix;
# only the memory decides).
export ELM_HQ=${ELM_HQ-$HOME/bin/hq-v0.27.0/hq}
# Pool ta (user, 2026-11-12/13) was meant as the H200 queue on partition gpu under the Slurm account
# cs5180.202710-staff (the user's TA account). No poolta queue or worker exists: queue 12 gpu-h200-ta and the manual
# workers on that account declared vram=sum(141), not a pool (docs/runs/gpu_log.md, 11-13 and 11-17), and no task used
# --pool ta. A --pool ta task is accepted and waits for ever until a worker declares "poolta=sum(1)"
# (docs/cluster_explorer.md d).
export ELM_HQ_POOLS="ta:h200"
elm_hq_vram() {
  case "$1" in
    h200) echo 141 ;;
    a100) echo 80 ;;
    *) return 1 ;;
  esac
}
# Explorer's course account has no hour budget: the QOS limits above are the only ones.
elm_check_budget() { return 0; }
