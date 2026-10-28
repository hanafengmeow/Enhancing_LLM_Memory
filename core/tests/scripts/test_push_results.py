"""push_results.py stays light: importing it (and shared_core.common.git.publish, which it runs) loads no torch,
transformers, pandas or numpy, since it runs in every job's end and on the laptop and was killed on a login node
(2026-10-15) for being too heavy; the git work is subprocess calls. Checked in a fresh interpreter."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HEAVY = ("torch", "transformers", "pandas", "numpy", "yaml.cyaml")   # yaml itself is needed for base.yaml

CODE = f"""
import importlib.util, sys
import shared_core.common.git.publish, shared_core.common.runs
spec = importlib.util.spec_from_file_location("push_results", {str(ROOT / "core" / "scripts" / "push_results.py")!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
heavy = sorted(m for m in sys.modules if m.split(".")[0] in {HEAVY!r})
print("HEAVY:" + ",".join(heavy))
"""


def test_push_results_imports_no_model_or_table_library():
    p = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert p.returncode == 0, p.stderr
    assert "HEAVY:\n" in p.stdout, p.stdout


def test_push_results_help_runs_without_a_data_root_or_a_git_remote():
    p = subprocess.run([sys.executable, str(ROOT / "core" / "scripts" / "push_results.py"), "--help"],
                       capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert p.returncode == 0 and "--sync" in p.stdout and "never a login" in p.stdout
