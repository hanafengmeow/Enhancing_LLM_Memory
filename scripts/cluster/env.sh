# Enter the project environment on Explorer:
#   source scripts/cluster/env.sh
# Every job and every interactive session does this first. Where things live (docs/cluster_explorer.md):
#   ELM_PROJECT  the git clone of this repository, ~/Enhancing_LLM_Memory (home: private, never purged);
#                every run folder is written here and reaches GitHub through git
#   ELM_JOBS     the jobs' code snapshots, ~/elm_jobs/<job id> (home): each job runs the code of the commit it was
#                submitted from, in a git worktree of the clone without data/ (job.sh makes it and removes it when
#                the job or chain ends well), so a pull into the clone never changes the code under a job
#   ELM_STORE    the course folder: the environment envs/elm, the model cache hf_cache and conda's package
#                cache (never purged monthly; deleted when the course closes)
#   ELM_LOGS     the job logs, ~/elm_logs (home)
# Nothing lives on /scratch, which is wiped on the first Tuesday of every month.
# Never run a bare `pip install`: the login shell's python is the shared miniconda,
# and pip would fall back to ~/.local in the home folder.
# submit.sh hands the login shell's variables to every job (--export=ALL). These would make python import another
# copy of the code (PYTHONPATH) or read another model cache than $HF_HOME/hub below (the cache variables override
# HF_HOME), while every git check passes; job.sh then sets PYTHONPATH to its snapshot's src, checks where elm
# comes from and prints the model cache.
unset PYTHONPATH HF_HUB_CACHE TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export ELM_PROJECT=${ELM_PROJECT:-$HOME/Enhancing_LLM_Memory}
export ELM_STORE=${ELM_STORE:-/courses/CS7980.202710/students/$USER}
export ELM_LOGS=${ELM_LOGS:-$HOME/elm_logs}
export ELM_JOBS=${ELM_JOBS:-$HOME/elm_jobs}
export ELM_ENV=$ELM_STORE/envs/elm
export PATH="$ELM_ENV/bin:$PATH"
export HF_HOME=$ELM_STORE/hf_cache
export CONDA_PKGS_DIRS=$ELM_STORE/conda_pkgs
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token   # a Hugging Face login, if ever needed, stays private (not in the course folder)
export GIT_OPTIONAL_LOCKS=0        # a `git status` never takes the index lock that another job's commit needs
export PYTHONNOUSERSITE=1
export PIP_NO_CACHE_DIR=1
export ELM_ACCOUNT=${ELM_ACCOUNT:-cs7980.202710}
# Partition gpu's QOS (sacctmgr show qos, 2026-10-18): at most 8 jobs submitted and 4 running per user, 4 GPUs; every
# task of a job array counts. submit.sh refuses a submission of more GPU tasks than this, and a packed shard job
# (submit.sh --shards N --pack: one job with N GPUs) with more GPUs than ELM_GPU_MAX_GPUS.
export ELM_GPU_MAX_SUBMIT=${ELM_GPU_MAX_SUBMIT:-8}
export ELM_GPU_MAX_GPUS=${ELM_GPU_MAX_GPUS:-4}
# ... and at most 1 GPU per job (MaxTRES gres/gpu=1, checked 2026-10-18 after a packed 4-GPU job stayed pending with
# reason QOSMaxGRESPerJob): submit.sh refuses --pack while this is 1.
export ELM_GPU_MAX_PER_JOB=${ELM_GPU_MAX_PER_JOB:-1}
# The files that change how a run executes (common/provenance.py CODE_PATHS: the same list). submit.sh refuses to
# submit while these differ from the clone's commit, and job.sh checks that its snapshot holds exactly these of
# the submitted commit.
export ELM_CODE_PATHS="src scripts config pyproject.toml requirements.txt requirements-gpu.txt"
if [ "$(command -v python)" != "$ELM_ENV/bin/python" ]; then
  echo "env.sh: WARNING: python is $(command -v python), expected $ELM_ENV/bin/python" >&2
fi
