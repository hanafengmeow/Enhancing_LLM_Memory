# Enter the project environment on the cluster (Explorer by default; the platform file below):
#   source scripts/cluster/env.sh
# Every job and every interactive session does this first. Where things live (docs/cluster_explorer.md):
#   ELM_PROJECT  the git clone of this repository, ~/Enhancing_LLM_Memory (home: private, never purged);
#                every run folder is written here and reaches GitHub through git
#   ELM_JOBS     the jobs' code snapshots, $ELM_JOBS/<job id> (~/elm_jobs; a platform file may move it, AICR: /work): each job runs the code of the commit it was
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
# CORE_DATA_ROOT and CORE_EXPERIMENT would point shared_core at another data/ than job.sh's (set after this file).
unset PYTHONPATH HF_HUB_CACHE TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE CORE_DATA_ROOT CORE_EXPERIMENT
export ELM_PROJECT=${ELM_PROJECT:-$HOME/Enhancing_LLM_Memory}
# The cluster: scripts/cluster/platforms/<ELM_PLATFORM>.sh (explorer when unset) sets the account, ELM_STORE (and ELM_JOBS, if not home), the
# partitions, the per-user limits and how to ask for a card; everything else here is the same on every platform.
export ELM_PLATFORM=${ELM_PLATFORM:-explorer}
ELM_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)    # the checkout this file is in: the clone or a job's snapshot
if [ -f "$ELM_HERE/scripts/cluster/platforms/$ELM_PLATFORM.sh" ]; then
  source "$ELM_HERE/scripts/cluster/platforms/$ELM_PLATFORM.sh"
else
  echo "env.sh: ERROR: no platform file scripts/cluster/platforms/$ELM_PLATFORM.sh (written: $(cd "$ELM_HERE/scripts/cluster/platforms" && ls *.sh | sed 's/\.sh$//' | tr '\n' ' '))" >&2
  return 2 2>/dev/null || exit 2
fi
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
# The files that change how a run executes, in three lists:
#   ELM_CAA_CODE_PATHS   CAA's code (src/elm's common/provenance.py CODE_PATHS: the same list): a CAA job's code commit
#   elm_job_code_paths E an experiment E's code: core/ and E/, their data/ left out (shared_core.common.provenance
#                        .code_paths: the same list); without E, CAA's
#   ELM_CODE_PATHS       every code file of the repository: CAA's, experiments.txt, core/ and every registered
#                        experiment folder, each without its data/ (a change under <name>/data/ is a result, not code)
# submit.sh refuses to submit while a file of ELM_CODE_PATHS differs from the clone's commit, and gives a job the last
# commit of its own list (ELM_COMMIT); job.sh checks that its snapshot holds exactly that commit's files of the list.
# The experiment folders come from experiments.txt at the repository root, the one registry (structure.md section 6),
# also read by tests/test_experiments.py and shared_core.common.config.registered_experiments.
export ELM_CAA_CODE_PATHS="src scripts config pyproject.toml requirements.txt requirements-gpu.txt"
elm_job_code_paths() {
  if [ -z "${1:-}" ]; then echo "$ELM_CAA_CODE_PATHS"; else echo "core :(exclude)core/data experiments.txt $1 :(exclude)$1/data"; fi
}
# elm_read_registry: reads experiments.txt into ELM_EXPERIMENTS (the folder names, space-separated) and ELM_CODE_PATHS
# (submit.sh pulls first and starts again from the pulled commit, so it reads the pulled registry).
elm_read_registry() {
  export ELM_EXPERIMENTS=$(sed -e 's/#.*//' "$ELM_HERE/experiments.txt" | awk 'NF {print $1}' | tr '\n' ' ')
  export ELM_CODE_PATHS="$ELM_CAA_CODE_PATHS experiments.txt core :(exclude)core/data$(for e in $ELM_EXPERIMENTS; do printf ' %s :(exclude)%s/data' "$e" "$e"; done)"
}
elm_read_registry
if [ "$(command -v python)" != "$ELM_ENV/bin/python" ]; then
  echo "env.sh: WARNING: python is $(command -v python), expected $ELM_ENV/bin/python" >&2
fi
