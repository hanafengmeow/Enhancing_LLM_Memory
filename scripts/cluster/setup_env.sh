#!/bin/bash
# Build or rebuild the Python environment $ELM_ENV (in the course folder, see env.sh) with the exact versions
# of scripts/cluster/elm.lock.txt, install this project into it (editable), and check the installed versions:
#   mkdir -p ~/elm_logs && sbatch scripts/cluster/setup_env.sh        (from the clone, ~/Enhancing_LLM_Memory)
# Without the lock file it installs the newest versions and writes the lock file: commit it.
# Safe to re-run after a timeout: pip keeps the packages it finished (they have a dist-info folder) and installs
# again the one it was writing. 8 h: on 2026-10-14 the install into the course folder took over 1.5 h and the
# 2 h limit cut it off inside torch (job 11086112).
#SBATCH -p short
#SBATCH -A cs7980.202710
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -J elm_env
#SBATCH -o /home/%u/elm_logs/env_%j.log
set -eo pipefail
ELM_PROJECT=${ELM_PROJECT:-$HOME/Enhancing_LLM_Memory}
module load anaconda3/2024.06
source "$ELM_PROJECT/scripts/cluster/env.sh"
LOCK="$ELM_PROJECT/scripts/cluster/elm.lock.txt"
TORCH_INDEX=https://download.pytorch.org/whl/cu128
mkdir -p "$ELM_STORE/envs" "$CONDA_PKGS_DIRS"
[ -x "$ELM_ENV/bin/python" ] || conda create -y -p "$ELM_ENV" python=3.12
PY=$ELM_ENV/bin/python
if [ -f "$LOCK" ]; then
  $PY -m pip install -r "$LOCK" --extra-index-url "$TORCH_INDEX"
else
  $PY -m pip install torch --index-url "$TORCH_INDEX"
  $PY -m pip install transformers==5.18.0 huggingface_hub==1.33.0 "accelerate>=0.34" pyyaml pandas numpy nameparser==1.1.3 Unidecode==1.3.8 tqdm requests python-dotenv jinja2
  { echo "# The exact package versions of the cluster environment envs/elm (pip freeze --exclude-editable, $(date +%F))."
    echo "# scripts/cluster/setup_env.sh installs from this file. Change it only on purpose, and commit the change."
    $PY -m pip freeze --exclude-editable; } > "$LOCK"
  echo "wrote $LOCK: commit it (code files must not differ from the commit when a job starts)"
fi
# The project itself, editable: its scripts import the package elm from src/ (not part of the lock file).
$PY -m pip install -e "$ELM_PROJECT" --no-deps
if diff <(grep -v '^#' "$LOCK" | sort -f) <($PY -m pip freeze --exclude-editable | sort -f); then
  echo "the installed versions are those of $LOCK"
else
  echo "WARNING: the installed versions differ from $LOCK (< the lock file, > installed)"
fi
$PY -c "import torch, transformers; print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'transformers', transformers.__version__)"
echo "done $(date)"
