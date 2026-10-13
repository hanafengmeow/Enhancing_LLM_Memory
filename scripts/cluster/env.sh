# Enter the project environment on Explorer:
#   source scripts/cluster/env.sh
# Every job and every interactive session does this first.
# Never run a bare `pip install`: the login shell's python is the shared miniconda,
# and pip would fall back to ~/.local in the home folder.
export ELM_ROOT=/scratch/feng.yi3
export ELM_ENV=$ELM_ROOT/envs/elm
export PATH="$ELM_ENV/bin:$PATH"
export HF_HOME=$ELM_ROOT/hf_cache
export CONDA_PKGS_DIRS=$ELM_ROOT/conda_pkgs
export PYTHONNOUSERSITE=1
export PIP_NO_CACHE_DIR=1
export ELM_ACCOUNT=${ELM_ACCOUNT:-cs7980.202710}
if [ "$(command -v python)" != "$ELM_ENV/bin/python" ]; then
  echo "env.sh: WARNING: python is $(command -v python), expected $ELM_ENV/bin/python" >&2
fi
