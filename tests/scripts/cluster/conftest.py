"""A throwaway stand-in for the cluster, for the tests of the shell scripts in scripts/cluster/ (no Slurm, no GPU,
no network): a bare "GitHub" remote, a clone that holds this project's package, config and cluster scripts plus a
stand-in stage, the core (core/: shared_core, its config and scripts) and a stand-in experiment folder registered in
experiments.txt (EXP, with its own stand-in stage), a "laptop" clone that pushes new code, an environment whose python
imports elm and shared_core from the clone (the editable installs; a job's PYTHONPATH, its snapshot's src, comes
first), the folder of the jobs' code snapshots, and stand-ins for scancel, sbatch and timeout that record how they
were called."""

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CODE_PATHS = "src scripts config pyproject.toml requirements.txt requirements-gpu.txt"   # env.sh ELM_CAA_CODE_PATHS
EXP = "fake_exp"                          # the stand-in experiment folder, registered in the template's experiments.txt
EXP_STAGE = f"{EXP}/scripts/sample/run.py"
EXP_CODE_PATHS = f"core :(exclude)core/data experiments.txt {EXP} :(exclude){EXP}/data"   # env.sh elm_job_code_paths

STAGE = '''"""A stand-in stage for the tests of scripts/cluster/: writes one run with the given status, then exits with the
given code ("kill": SIGTERM, as at a time limit). With --shard K/N (a packed job runs N of them at once) it writes
shard K's own folder, takes the K-th of comma-separated statuses and codes ("partial,complete" "0,1"), prints the GPU
it was given and waits until all its job's shards have started (ELM_PACK of them, else N; a shard started after the
others ended exits 9 after 60 s)."""
import os
import signal
import sys
import time
from pathlib import Path

from elm.common import config, runs, shards

args = sys.argv[1:]
shard = shards.parse_shard(args[args.index("--shard") + 1]) if "--shard" in args else None
status, code = (a.split(",")[shard[0] - 1] if shard and "," in a else a for a in args[:2])
if shard:
    k, n = shard
    print(f"shard {k}/{n} on gpu {os.environ.get('CUDA_VISIBLE_DEVICES', 'none')}")
    started = Path(os.environ["STUB_LOG"]).with_name("started")
    started.mkdir(exist_ok=True)
    (started / f"{k}of{n}").touch()
    deadline = time.time() + 60
    while len(list(started.glob(f"*of{n}"))) < int(os.environ.get("ELM_PACK", n)):   # the job's shards (--only-shards: fewer than N)
        if time.time() > deadline:
            sys.exit(9)
        time.sleep(0.05)
run = runs.new_run_dir("filter", "m", shards.shard_tag(f"t-{status}", shard))
runs.check_settings(run, {"a": 1})
runs.write_run_card(run, date=runs.today(), model="m", settings={"a": 1}, status=status)
# where the code's config and prompts are read, and where the data is written (a job: the snapshot and the clone)
print(f"stage: config {config.load_config()['model']['default']} from {config.CONFIG_DIR} | prompt {config.prompt_path('open_question.json')} | data {config.data_root()}")
if code == "kill":
    os.kill(os.getpid(), signal.SIGTERM)
sys.exit(int(code))
'''


EXP_STAGE_TEXT = f'''"""The stand-in experiment's stage: writes one run of {EXP} through shared_core with the given status, then
exits with the given code."""
import sys

from shared_core.common import config, runs

config.use_experiment("{EXP}")
status, code = sys.argv[1:3]
run = runs.new_run_dir("sample", "m", f"t-{{status}}")
runs.check_settings(run, {{"a": 1}})
runs.write_run_card(run, date=runs.today(), model="m", settings={{"a": 1}}, status=status)
print(f"experiment stage: data {{config.data_root()}} | core config {{config.CONFIG_DIR}}")
sys.exit(int(code))
'''


# The stand-in python is this test's interpreter, whose environment installs elm, shared_core and the experiments in
# editable form from THIS checkout (__editable__*.pth). Its sitecustomize takes those paths out of sys.path again, so
# the stand-in sees only what it is given: elm from the clone's src (the editable install it stands in for) and,
# as on the cluster, no shared_core unless a job or sync.sh puts it on PYTHONPATH; nothing can reach this checkout.
NO_EDITABLE = """import glob, os, site, sys
for d in site.getsitepackages():
    for pth in glob.glob(os.path.join(d, "__editable__*.pth")):
        for line in open(pth, encoding="utf-8").read().splitlines():
            if line.strip() in sys.path:
                sys.path.remove(line.strip())
"""


def sh(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
    return path


@dataclass
class FakeCluster:
    root: Path
    remote: Path
    clone: Path
    store: Path
    logs: Path
    jobs: Path
    stub_log: Path
    env: dict = field(default_factory=dict)

    def python_imports_elm_from(self, src: Path, first: bool = False) -> None:
        """The environment's python ($ELM_STORE/envs/elm/bin/python): this interpreter with ``src`` appended to
        PYTHONPATH, standing in for the editable install of elm (a PYTHONPATH set by job.sh comes first, as it does
        on the cluster). shared_core and the experiments are not installed, as in the cluster's environment of
        2026-10-14: a job and sync.sh put them on PYTHONPATH themselves. ``first``: ``src`` goes before PYTHONPATH,
        an install that would shadow the job's snapshot (a folder holding a copy of elm, or of shared_core)."""
        site = self.root / "no_editable"
        site.mkdir(exist_ok=True)
        (site / "sitecustomize.py").write_text(NO_EDITABLE, encoding="utf-8")
        q = shlex.quote(str(src)) + ":" + shlex.quote(str(site))
        path = f'PYTHONPATH={q}"${{PYTHONPATH:+:$PYTHONPATH}}" ' if first else f'PYTHONPATH="${{PYTHONPATH:+$PYTHONPATH:}}"{q} '
        executable(self.store / "envs" / "elm" / "bin" / "python",
                   f"#!/bin/sh\n{path}PYTHONDONTWRITEBYTECODE=1 exec {shlex.quote(sys.executable)} \"$@\"\n")

    def submitted(self) -> dict:
        """The variables submit.sh hands a job submitted now: the clone's commit (ELM_HEAD) and last code commit."""
        return {"ELM_HEAD": sh(self.clone, "rev-parse", "HEAD"),
                "ELM_COMMIT": sh(self.clone, "log", "-1", "--format=%H", "--", *CODE_PATHS.split())}

    def push_from_laptop(self, path: str, text: str, pull: bool = True) -> str:
        """A laptop commits ``text`` into ``path`` and pushes it; the clone then pulls it (what submit.sh's sync
        does; ``pull=False`` leaves that to the test). Returns the new commit."""
        laptop = self.root / "laptop"
        if not laptop.exists():
            subprocess.run(["git", "clone", "-q", str(self.remote), str(laptop)], check=True)
            sh(laptop, "config", "user.name", "Test User")
            sh(laptop, "config", "user.email", "test@example.com")
        sh(laptop, "pull", "-q", "--rebase", "origin", "main")
        (laptop / path).parent.mkdir(parents=True, exist_ok=True)
        (laptop / path).write_text(text, encoding="utf-8")
        sh(laptop, "add", "--", path)
        sh(laptop, "commit", "-q", "-m", f"new code: {path}")
        sh(laptop, "push", "-q", "origin", "main")
        if pull:
            sh(self.clone, "pull", "-q", "--rebase", "origin", "main")
        return sh(self.clone if pull else laptop, "rev-parse", "HEAD")

    def snapshot(self, key: str) -> Path:
        """The code snapshot of job (or array) ``key``."""
        return self.jobs / key

    def run(self, script: str, *args: str, slurm: dict | None = None) -> subprocess.CompletedProcess:
        env = {**self.env, **(slurm or {})}
        return subprocess.run([shutil.which("bash") or "bash", str(self.clone / script), *args], cwd=self.clone,
                              env=env, capture_output=True, text=True, timeout=300)

    def python_records_calls(self) -> None:
        """The environment's python becomes a stand-in that records its call in ``calls()`` and fails: for the
        checks that a script runs no Python at all (submit.sh on a login node)."""
        executable(self.store / "envs" / "elm" / "bin" / "python",
                   '#!/bin/sh\necho "python $*" >> "$STUB_LOG"\nexit 1\n')

    def calls(self) -> list[str]:
        """The calls of the stand-in scancel, sbatch and (python_records_calls) python, in order."""
        return self.stub_log.read_text(encoding="utf-8").splitlines() if self.stub_log.exists() else []

    def git(self, *args: str) -> str:
        """git in the clone."""
        return sh(self.clone, *args)

    def remote_files(self) -> set[str]:
        return set(sh(self.remote, "ls-tree", "-r", "--name-only", "main").splitlines())


@pytest.fixture(scope="session")
def project_template():
    """This project's package, config and cluster scripts and the stand-in stage, committed once in a repository."""
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix=".tmp_template_") as d:
        t = Path(d) / "template"
        shutil.copytree(ROOT / "src" / "elm", t / "src" / "elm", ignore=shutil.ignore_patterns("__pycache__", ".tmp*"))
        shutil.copytree(ROOT / "config", t / "config")
        shutil.copytree(ROOT / "scripts" / "cluster", t / "scripts" / "cluster", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / ".gitignore", t / ".gitignore")
        (t / "scripts" / "fake").mkdir()
        (t / "scripts" / "fake" / "run.py").write_text(STAGE, encoding="utf-8")
        for part in ("src", "config", "scripts"):                      # the core, without its tests and data/
            shutil.copytree(ROOT / "core" / part, t / "core" / part, ignore=shutil.ignore_patterns("__pycache__"))
        (t / "core" / "data" / "inputs").mkdir(parents=True)
        (t / "core" / "data" / "inputs" / "kept.txt").write_text("an input the core keeps\n", encoding="utf-8")
        header = "".join(ln for ln in (ROOT / "experiments.txt").read_text(encoding="utf-8").splitlines(True) if ln.startswith("#"))
        (t / "experiments.txt").write_text(header + f"{EXP} the stand-in experiment of the cluster tests\n", encoding="utf-8")
        (t / EXP / "src" / EXP).mkdir(parents=True)
        (t / EXP / "src" / EXP / "__init__.py").write_text('"""The stand-in experiment."""\n', encoding="utf-8")
        (t / EXP / "scripts" / "sample").mkdir(parents=True)
        (t / EXP / "scripts" / "sample" / "run.py").write_text(EXP_STAGE_TEXT, encoding="utf-8")
        (t / EXP / "data" / "inputs").mkdir(parents=True)
        (t / EXP / "data" / "inputs" / "copied.txt").write_text("an input copied into the experiment\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q", "-b", "main", str(t)], check=True)
        sh(t, "config", "user.name", "Test User")
        sh(t, "config", "user.email", "test@example.com")
        sh(t, "add", "-A")
        sh(t, "commit", "-q", "-m", "the code")
        yield t


@pytest.fixture()
def cluster(project_template, tmp_dir):
    remote, clone = tmp_dir / "github.git", tmp_dir / "clone"
    subprocess.run(["git", "clone", "-q", "--bare", str(project_template), str(remote)], check=True)
    subprocess.run(["git", "clone", "-q", str(remote), str(clone)], check=True)
    sh(clone, "config", "user.name", "Test User")
    sh(clone, "config", "user.email", "test@example.com")
    bin_dir, home = tmp_dir / "bin", tmp_dir / "home"
    home.mkdir()
    c = FakeCluster(root=tmp_dir, remote=remote, clone=clone, store=tmp_dir / "store", logs=tmp_dir / "logs",
                    jobs=home / "elm_jobs", stub_log=tmp_dir / "calls.txt")
    for name in ("scancel", "sbatch"):            # sbatch answers a new job id per call: 4243, 4244, ... (the calls so far)
        executable(bin_dir / name, f'#!/bin/sh\necho "{name} $*" >> "$STUB_LOG"\n'
                                   + ('echo "Submitted batch job $((4242 + $(wc -l < "$STUB_LOG")))"\n'
                                      # what --export=ALL hands the job of the experiment's variables
                                      'echo "ELM_EXPERIMENT=${ELM_EXPERIMENT:-} CORE_DATA_ROOT=${CORE_DATA_ROOT:-} '
                                      'CORE_EXPERIMENT=${CORE_EXPERIMENT:-}" >> "$STUB_LOG.env"\n' if name == "sbatch" else ""))
    executable(bin_dir / "timeout", '#!/bin/sh\nshift\nexec "$@"\n')    # macOS has none; the limit is not tested
    c.python_imports_elm_from(clone / "src")
    decoy = tmp_dir / "old_clone" / "src"                               # another copy of elm on the login shell's path
    (decoy / "elm").mkdir(parents=True)
    (decoy / "elm" / "__init__.py").write_text('"""An old copy."""\n', encoding="utf-8")
    # nothing of the test process's own setup reaches the stand-in: CORE_DATA_ROOT or CORE_EXPERIMENT left by a core test
    # would point core's push at this repository instead of the stand-in's clone
    keep = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "ELM_", "CORE_", "PYTHON", "GIT_", "HF_"))}
    c.env = {**keep, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "HOME": str(home), "USER": "tester",
             "ELM_PROJECT": str(clone), "ELM_STORE": str(c.store), "ELM_LOGS": str(c.logs), "ELM_JOBS": str(c.jobs),
             "STUB_LOG": str(c.stub_log), "ELM_RUN_DATE": "2026-10-16", **c.submitted(), "GIT_CONFIG_NOSYSTEM": "1",
             "PYTHONPATH": str(decoy), "HF_HUB_CACHE": str(tmp_dir / "another_cache")}   # --export=ALL brings these
    return c
