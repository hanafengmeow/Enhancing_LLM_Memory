#!/bin/bash
# Download model weights into $HF_HOME (the course folder's hf_cache, see env.sh):
#   mkdir -p ~/elm_logs && sbatch scripts/cluster/download_models.sh [name ...]
# Each name is a key of config/models.yaml (default: base.yaml model.default, qwen3-32b); the model's hf_id is
# downloaded. An unknown name stops the job before anything is downloaded.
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
HF_IDS=$(python - "$@" <<'PY'
import sys
from elm.common.config import ConfigError, model_spec
try:
    for name in sys.argv[1:] or [None]:
        print(model_spec(name)["hf_id"])
except ConfigError as e:
    sys.exit(f"download_models.sh: {e}")
PY
)
for m in $HF_IDS; do echo "download $m $(date)"; hf download "$m"; done
du -sh "$HF_HOME/hub"
echo "done $(date)"
