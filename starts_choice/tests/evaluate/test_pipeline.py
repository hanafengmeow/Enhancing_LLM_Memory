"""The evaluate step is parked (pipeline.py's docstring): its run refuses, by the command too, until the read of the
numbered questions is designed after the first look at the raw rows (the user, 2026-11-30)."""

import importlib.util
from pathlib import Path

import pytest

from shared_core.common.runs import RunConfigError

from starts_choice.evaluate.pipeline import run_evaluate


def test_the_run_is_refused_until_the_read_is_designed():
    with pytest.raises(RunConfigError, match="parked.*after the first look"):
        run_evaluate("evaluate_any.yaml")


def test_the_command_refuses_too():
    f = Path(__file__).resolve().parents[2] / "scripts" / "evaluate" / "run.py"
    spec = importlib.util.spec_from_file_location("evaluate_run", f)
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    with pytest.raises(RunConfigError, match="parked"):
        run.main(["--exp", "evaluate_any.yaml"])
