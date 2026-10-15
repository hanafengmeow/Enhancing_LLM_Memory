# Enter the project environment on Explorer:
#   source scripts/cluster/env.sh
# Every job and every interactive session does this first. Where things live (docs/cluster.md):
#   ELM_PROJECT  the git clone of this repository, ~/Enhancing_LLM_Memory (home: private, never purged);
#                every run folder is written here and reaches GitHub through git
#   ELM_STORE    the course folder: the environment envs/elm, the model cache hf_cache and conda's package
#                cache (never purged monthly; deleted when the course closes)
#   ELM_LOGS     the job logs, ~/elm_logs (home)
# Nothing lives on /scratch, which is wiped on the first Tuesday of every month.
# Never run a bare `pip install`: the login shell's python is the shared miniconda,
# and pip would fall back to ~/.local in the home folder.
# submit.sh hands the login shell's variables to every job (--export=ALL). These would make python import another
# copy of the code (PYTHONPATH) or read another model cache than $HF_HOME/hub below (the cache variables override
# HF_HOME), while every git check passes; job.sh then checks where elm comes from and prints the model cache.
unset PYTHONPATH HF_HUB_CACHE TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export ELM_PROJECT=${ELM_PROJECT:-$HOME/Enhancing_LLM_Memory}
export ELM_STORE=${ELM_STORE:-/courses/CS7980.202710/students/$USER}
export ELM_LOGS=${ELM_LOGS:-$HOME/elm_logs}
export ELM_ENV=$ELM_STORE/envs/elm
export PATH="$ELM_ENV/bin:$PATH"
export HF_HOME=$ELM_STORE/hf_cache
export CONDA_PKGS_DIRS=$ELM_STORE/conda_pkgs
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token   # a Hugging Face login, if ever needed, stays private (not in the course folder)
export GIT_OPTIONAL_LOCKS=0        # a `git status` never takes the index lock that another job's commit needs
export PYTHONNOUSERSITE=1
export PIP_NO_CACHE_DIR=1
export ELM_ACCOUNT=${ELM_ACCOUNT:-cs7980.202710}
# The files that change how a run executes (common/provenance.py CODE_PATHS: the same list). job.sh compares only
# these with the submitted commit, so a docs or HANDOFF commit never stops a waiting job.
export ELM_CODE_PATHS="src scripts config pyproject.toml requirements.txt requirements-gpu.txt"
if [ "$(command -v python)" != "$ELM_ENV/bin/python" ]; then
  echo "env.sh: WARNING: python is $(command -v python), expected $ELM_ENV/bin/python" >&2
fi
