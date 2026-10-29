"""An upstream run whose data file is not here fetched from Hugging Face before a step reads it (the user, 2026-10-28:
"check whether the data is here, and download it from Hugging Face when it is not").

gen-select's data files live on Hugging Face only (.gitignore; git holds each run's run.json and README.md), so a fresh
clone, or a cluster job reading a run made on the laptop, has the run's card but not its file. ``complete_run_here``
then runs core/scripts/fetch.py for that run in a subprocess (its own process, so the job's HF_HUB_OFFLINE=1 and the
already imported libraries stay as they are), which downloads every file the run lists in gen_select/data/offsite.csv
and checks each against its sha256 there; then the run is checked again as complete_run_dir checks it. Anything else
(a run of another step, an incomplete or missing run, a fetch that fails, a file still missing) is refused.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from shared_core.common.files import stored_path
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref

from .answer_run import complete_run_dir

EXPERIMENT = "gen_select"
FETCH_SCRIPT = Path(__file__).resolve().parents[4] / "core" / "scripts" / "fetch.py"


def complete_run_here(ref: str | Path, step: str, out_name: str, run=subprocess.run) -> Path:
    """The folder of a complete run of ``step`` holding ``out_name`` here, fetched first when only its file is
    missing (module docstring). ``run``: the subprocess runner (the tests give their own)."""
    try:
        return complete_run_dir(ref, step, out_name)
    except UpstreamError:
        d = resolve_run(ref)
        card = read_run_card(d)
        if (not card or card.get("status") != COMPLETE or not run_ref(d).startswith(f"{step}/")
                or stored_path(d / out_name).exists()):
            raise
    print(f"[{step}] {run_ref(d)}: {out_name} is not here; fetching it from Hugging Face")
    done = run([sys.executable, str(FETCH_SCRIPT), "--experiment", EXPERIMENT, "--runs", run_ref(d)],
               env={**os.environ, "HF_HUB_OFFLINE": "0"})
    if done.returncode != 0:
        raise UpstreamError(f"{run_ref(d)}: the fetch from Hugging Face failed (exit {done.returncode})")
    return complete_run_dir(ref, step, out_name)
