#!/bin/bash
# Build or rebuild the Python environment $ELM_ENV (in the course folder, see env.sh) with the exact versions
# of scripts/cluster/elm.lock.txt, install this project, core/ (shared_core) and every experiment folder of
# experiments.txt into it (editable), and check the result:
#   mkdir -p ~/elm_logs && sbatch scripts/cluster/setup_env.sh        (from the clone, ~/Enhancing_LLM_Memory)
# On another cluster the #SBATCH lines below are Explorer's: give that platform's partition and account, e.g. on AICR
#   ELM_PLATFORM=aicr sbatch -p cpu -A p2026_0141_neu scripts/cluster/setup_env.sh        (2026-12-07: 5 minutes)
# Without the lock file it installs the newest versions and writes the lock file: commit it.
# Safe to re-run after a timeout: an environment whose python has no pip (conda create cut off) is created again,
# pip keeps the packages it finished, and a package cut off in the middle (files of its RECORD missing) is
# installed again. It ends with "done" only when every file is there, `pip check` passes and the versions are
# those of the lock file; otherwise it exits with status 1. 8 h: on 2026-10-14 the install into the course folder
# took over 1.5 h and the 2 h limit cut it off inside torch (job 11086112).
#SBATCH -p short
#SBATCH -A cs7980.202710
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -J elm_env
#SBATCH -o /home/%u/elm_logs/env_%j.log
set -eo pipefail
ELM_PROJECT=${ELM_PROJECT:-$HOME/Enhancing_LLM_Memory}
source "$ELM_PROJECT/scripts/cluster/env.sh"
module load "$ELM_CONDA_MODULE"     # the platform file's (Explorer: anaconda3/2024.06)
export PATH="$ELM_ENV/bin:$PATH"    # env.sh's order: the environment's python before the module's
LOCK="$ELM_PROJECT/scripts/cluster/elm.lock.txt"
TORCH_INDEX=https://download.pytorch.org/whl/cu128
PY=$ELM_ENV/bin/python
mkdir -p "$ELM_STORE/envs" "$CONDA_PKGS_DIRS"
# An environment counts only when its python runs pip: a conda create cut off in the middle leaves a python
# without pip, and testing for python alone would skip the create and fail at the first pip install. conda
# create -y replaces such an unfinished environment.
if ! "$PY" -m pip --version >/dev/null 2>&1; then
  [ ! -e "$ELM_ENV" ] || echo "the environment $ELM_ENV is unfinished (no python with pip): creating it again"
  conda create -y -p "$ELM_ENV" python=3.12
fi
# --no-compile: no .pyc files at install time (python writes them at the first import); a job cut off while pip
# compiled thousands of files on the course disk is one less way to leave a package half written.
if [ -f "$LOCK" ]; then
  "$PY" -m pip install --no-compile -r "$LOCK" --extra-index-url "$TORCH_INDEX"
else
  "$PY" -m pip install --no-compile torch --index-url "$TORCH_INDEX"
  "$PY" -m pip install --no-compile transformers==5.18.0 huggingface_hub==1.33.0 "accelerate>=0.34" pyyaml pandas numpy nameparser==1.1.3 Unidecode==1.3.8 tqdm requests python-dotenv jinja2
  { echo "# The exact package versions of the cluster environment envs/elm (pip freeze --exclude-editable, $(date +%F))."
    echo "# scripts/cluster/setup_env.sh installs from this file. Change it only on purpose, and commit the change."
    "$PY" -m pip freeze --exclude-editable; } > "$LOCK"
  echo "wrote $LOCK: commit it (code files must not differ from the commit when a job starts)"
fi
# A package counts as installed once its dist-info folder exists, but a job cut off in the middle of its files
# leaves it incomplete, and pip never looks again: every package's RECORD (the list of its files, which pip
# writes last) is read, and a package with a missing file, or without RECORD, is installed again at the same
# version. RECORD is read by hand: importlib.metadata's `files` leaves missing files out (Python 3.12). .pyc
# files do not count (python rebuilds them); packages conda installed may have no RECORD; the project itself is
# installed below.
damaged() {
  "$PY" - <<'EOF'
import csv
import importlib.metadata as md
import sys
for dist in md.distributions():
    name = dist.metadata["Name"]
    if not name:
        print(f"WARNING: a dist-info folder without a name: {getattr(dist, '_path', '?')}", file=sys.stderr)
        continue
    # an editable project (this project, core/, each experiment) is installed again below in any case; its source
    # tree holds setuptools' <name>.egg-info, which has no RECORD and is on sys.path through the editable install
    # (2026-11-13, job 11847935: gen_select and shared_core were listed, then "No matching distribution found for
    # gen_select==0.1.0" from PyPI)
    path = str(getattr(dist, "_path", ""))
    if name.lower() == "elm" or path.endswith(".egg-info") or '"editable": true' in (dist.read_text("direct_url.json") or ""):
        continue
    record = dist.read_text("RECORD")
    if record is None:
        broken = (dist.read_text("INSTALLER") or "").strip() != "conda"
    else:
        listed = [row[0] for row in csv.reader(record.splitlines()) if row]
        broken = any(not f.endswith(".pyc") and not dist.locate_file(f).exists() for f in listed)
    if broken:
        print(f"{name}=={dist.version}")
EOF
}
BAD=$(damaged)
if [ -n "$BAD" ]; then
  echo "packages with missing files (an install cut off in the middle), installed again: $(echo $BAD)"
  # $BAD unquoted on purpose: one name==version per word
  "$PY" -m pip install --no-compile --no-deps --force-reinstall $BAD --extra-index-url "$TORCH_INDEX"
  BAD=$(damaged)
  [ -z "$BAD" ] || { echo "ERROR: files still missing after the reinstall: $(echo $BAD)"; exit 1; }
fi
# The project itself, editable: its scripts import the package elm from src/ (not part of the lock file); and so are
# core/ (shared_core, which an experiment imports) and each registered experiment (env.sh ELM_EXPERIMENTS).
"$PY" -m pip install --no-compile -e "$ELM_PROJECT" --no-deps
"$PY" -m pip install --no-compile -e "$ELM_PROJECT/core" --no-deps
for e in $ELM_EXPERIMENTS; do "$PY" -m pip install --no-compile -e "$ELM_PROJECT/$e" --no-deps; done
"$PY" -m pip check || { echo "ERROR: pip check found packages whose requirements are not met (above)"; exit 1; }
if diff <(grep -v '^#' "$LOCK" | sort -f) <("$PY" -m pip freeze --exclude-editable | sort -f); then
  echo "the installed versions are those of $LOCK"
else
  echo "ERROR: the installed versions differ from $LOCK (< the lock file, > installed)"
  exit 1
fi
# on a compute node (this job): the packages the stages import at load, matplotlib included (code-review CL-1)
"$PY" -c "import torch, transformers, matplotlib; print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'transformers', transformers.__version__, 'matplotlib', matplotlib.__version__)"
echo "done $(date)"
