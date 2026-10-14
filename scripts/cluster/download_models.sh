#!/bin/bash
# Download model weights into $HF_HOME (the course folder's hf_cache, see env.sh):
#   mkdir -p ~/elm_logs && sbatch scripts/cluster/download_models.sh [model ...]    (default: Qwen/Qwen3-32B)
# Jobs never download (job.sh sets HF_HUB_OFFLINE=1), so every model a job uses comes from here.
#SBATCH -p short
#SBATCH -A cs7980.202710
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -J elm_models
#SBATCH -o /home/%u/elm_logs/models_%j.log
set -eo pipefail
ELM_PROJECT=${ELM_PROJECT:-$HOME/Enhancing_LLM_Memory}
source "$ELM_PROJECT/scripts/cluster/env.sh"
mkdir -p "$HF_HOME"
MODELS=("$@")
[ ${#MODELS[@]} -gt 0 ] || MODELS=(Qwen/Qwen3-32B)
for m in "${MODELS[@]}"; do echo "download $m $(date)"; hf download "$m"; done
du -sh "$HF_HOME/hub"
echo "done $(date)"
