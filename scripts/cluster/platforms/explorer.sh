# The Explorer cluster (Northeastern Research Computing; docs/cluster_explorer.md): what scripts/cluster/ needs to know
# about it. env.sh sources the file of $ELM_PLATFORM (explorer when unset; submit.sh --platform sets it, and the jobs
# inherit it through sbatch --export=ALL). Everything else in scripts/cluster/ is the same on every platform. A
# platform file defines exactly these names (NCSA Delta: delta.sh).
#   ELM_ACCOUNT          the Slurm account every job is charged to (the default account is cs5180.202710: never rely on it)
#   ELM_STORE            where the environment envs/elm and the model cache hf_cache live (never purged monthly)
#   ELM_CONDA_MODULE     the module setup_env.sh loads for conda
#   ELM_GPU_PARTITION    the GPU partition a job runs on by default ...
#   ELM_GPU_PARTITIONS   ... and every GPU partition submit.sh --partition takes, each NAME:MAX_HOURS
#   ELM_CPU_PARTITION    the partition of the CPU jobs: a merge, the checks of a vectors run, a backup, sync.sh, --gpu none
#   ELM_CPU_ARGS         sbatch options every CPU job adds (empty here; Delta: one A40, as its account takes GPU jobs only)
#   ELM_GPU_MAX_SUBMIT, ELM_GPU_MAX_GPUS, ELM_GPU_MAX_PER_JOB   the per-user limits submit.sh refuses beyond
#   ELM_GPU_CARDS        the cards --gpu takes here
#   elm_gpu_args CARD N  prints the sbatch options asking for N cards of CARD (one of ELM_GPU_CARDS); fails for another
#   elm_check_budget CARD HOURS GPUS [CARD HOURS GPUS ...]   fails, saying why, when a submission's jobs (cpu: the CPU
#                        jobs) could use more hours than the allocation holds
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
# Explorer's course account has no hour budget: the QOS limits above are the only ones.
elm_check_budget() { return 0; }
