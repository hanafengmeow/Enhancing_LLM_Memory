#!/bin/bash
# Download model weights into hf_cache, from the project root on scratch:
#   sbatch scripts/cluster/download_models.sh [model ...]
#SBATCH -p short
#SBATCH -A cs7980.202710
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -J elm_models
#SBATCH -o /scratch/feng.yi3/logs/models_%j.log
set -eo pipefail
ELM_PROJECT=${ELM_PROJECT:-/scratch/feng.yi3/Enhancing_LLM_Memory}
source "$ELM_PROJECT/scripts/cluster/env.sh"
MODELS=("$@")
[ ${#MODELS[@]} -gt 0 ] || MODELS=(Qwen/Qwen3-0.6B Qwen/Qwen3-32B)
for m in "${MODELS[@]}"; do echo "download $m $(date)"; hf download "$m"; done
du -sh "$HF_HOME"
echo "done $(date)"
