#!/bin/bash
# Download model weights into $HF_HOME (the course folder's hf_cache, see env.sh):
#   mkdir -p ~/elm_logs && sbatch scripts/cluster/download_models.sh [name ...]
# Each name is a key of config/models.yaml (default: base.yaml model.default, qwen3-32b) or, for a model only the core
# and the experiments use (qwen2.5-72b, gemma-4-31b), of core/config/models.yaml, read as a file (scripts/ never
# imports shared_core); the model's hf_id is downloaded. An unknown name stops the job before anything is downloaded.
# On another cluster the #SBATCH lines below are Explorer's: give that platform's partition and account, e.g. on AICR
#   ELM_PLATFORM=aicr sbatch -p cpu -A p2026_0141_neu scripts/cluster/download_models.sh qwen2.5-72b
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
import yaml
from elm.common.config import ROOT, ConfigError, model_spec
core = yaml.safe_load((ROOT / "core" / "config" / "models.yaml").read_text(encoding="utf-8")) or {}
for name in sys.argv[1:] or [None]:
    try:
        print(model_spec(name)["hf_id"])
    except ConfigError as e:
        if name in core and (core[name] or {}).get("hf_id"):
            print(core[name]["hf_id"])
        else:
            sys.exit(f"download_models.sh: {e} (nor a key of core/config/models.yaml)")
PY
)
for m in $HF_IDS; do echo "download $m $(date)"; hf download "$m"; done
du -sh "$HF_HOME/hub"
echo "done $(date)"
