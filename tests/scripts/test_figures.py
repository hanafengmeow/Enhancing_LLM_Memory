"""scripts/figures.py: draws a run's figures again from its own tables, by its stage (run.json), and refuses a folder
that is no run or a stage without figures."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from elm.stages.evaluate.results import BIN_INTERVAL_COLUMNS, BIN_INTERVALS_FILE

V = "real-c1-mean-L4-a0.1-p1gen-plus"
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "figures.py"     # found from the test, not from the working folder


def _script(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=Path(__file__).parent)


def test_the_script_draws_by_stage_and_refuses_what_it_cannot(tmp_dir):
    run = tmp_dir / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"run_id": "run", "step": "evaluate", "status": "complete"}), encoding="utf-8")
    rows = [{"run": "steer/x", "setting_id": sid, "kind": kind, "group": "known", "variant": "all", "bin": "0-2", "metric": "m", "n": 3,
             "mean": m, "ci_low": m - 0.1, "ci_high": m + 0.1} for sid, kind, m in (("baseline", "baseline", 0.1), (V, "real", 0.5), (f"{V}:controls", "controls", 0.2))]
    pd.DataFrame(rows, columns=list(BIN_INTERVAL_COLUMNS)).to_csv(run / BIN_INTERVALS_FILE, index=False)
    done = _script(str(run))
    assert done.returncode == 0 and done.stdout.split() == [f"figures/bins_m_known_{V}.png"], done.stderr          # no info rows: no info figure
    assert (run / "figures" / "README.md").exists() and (run / "figures" / f"bins_m_known_{V}.png").exists()
    (run / "run.json").write_text(json.dumps({"run_id": "run", "step": "label", "status": "complete"}), encoding="utf-8")
    refused = _script(str(run))
    assert refused.returncode == 1 and "stage 'label', which has no figures" in refused.stderr
    assert _script(str(tmp_dir / "nowhere")).returncode == 1 and "has no run.json" in _script(str(tmp_dir / "nowhere")).stderr
    empty = tmp_dir / "empty"
    empty.mkdir()
    (empty / "run.json").write_text(json.dumps({"run_id": "empty", "step": "analysis", "status": "complete"}), encoding="utf-8")
    nothing = _script(str(empty))
    assert nothing.returncode == 0 and "nothing to draw" in nothing.stdout
