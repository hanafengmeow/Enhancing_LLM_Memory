#!/bin/bash
# Build or rebuild the Python environment envs/elm, from the project root on scratch:
#   sbatch scripts/cluster/setup_env.sh
#SBATCH -p short
#SBATCH -A cs7980.202710
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -J elm_env
#SBATCH -o /scratch/feng.yi3/logs/env_%j.log
set -eo pipefail
ELM_PROJECT=${ELM_PROJECT:-/scratch/feng.yi3/Enhancing_LLM_Memory}
module load anaconda3/2024.06
source "$ELM_PROJECT/scripts/cluster/env.sh"
[ -x "$ELM_ENV/bin/python" ] || conda create -y -p "$ELM_ENV" python=3.12
PY=$ELM_ENV/bin/python
if [ -f "$ELM_ROOT/envs/elm.lock.txt" ]; then
  $PY -m pip install -r "$ELM_ROOT/envs/elm.lock.txt" --extra-index-url https://download.pytorch.org/whl/cu128
else
  $PY -m pip install torch --index-url https://download.pytorch.org/whl/cu128
  $PY -m pip install transformers==5.18.0 huggingface_hub==1.33.0 "accelerate>=0.34" pyyaml pandas numpy nameparser==1.1.3 Unidecode==1.3.8 tqdm requests python-dotenv jinja2
  $PY -m pip freeze --exclude-editable > "$ELM_ROOT/envs/elm.lock.txt"
fi
# The project itself, editable: its scripts import the package elm from src/ (not part of the lock file).
$PY -m pip install -e "$ELM_PROJECT" --no-deps
$PY -c "import torch, transformers; print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'transformers', transformers.__version__)"
echo "done $(date)"
