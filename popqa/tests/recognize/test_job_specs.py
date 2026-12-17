"""The two smoke job specs of the recognize step (design 9: every GPU step runs --limit 5 first, its rows read by hand):
each goes through scripts/recognize/run.py's own argument parser as the job would run it, on Qwen3-32B's pool of 8
starts, 5 texts, unsharded, on an H200; the parse is stopped before main() does any work."""

import argparse
import importlib.util
import re
import shlex
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[2]                 # popqa/
REPO = FOLDER.parent
SMOKES = {"recognize_binary_smoke.job": "recognize_binary_v1.yaml",
          "recognize_comparative_smoke.job": "recognize_comparative_v2.yaml"}   # v2: the reply rule (2026-12-17)


class Parsed(Exception):
    pass


def _spec(path: Path) -> dict:
    text = path.read_text()
    out = {k: re.search(rf"^JOB_{k}=(\S+)", text, re.M).group(1) for k in ("SCRIPT", "GPU", "HOURS", "NAME")}
    return {**out, "ARGS": shlex.split(re.search(r"^JOB_ARGS=\((.*)\)", text, re.M).group(1))}


def test_the_recognize_specs_are_the_two_smoke_runs():
    assert sorted(p.name for p in (FOLDER / "jobs").glob("recognize_*.job")) == sorted(SMOKES)


@pytest.mark.parametrize("name", sorted(SMOKES))
def test_a_smoke_spec_parses_as_the_job_runs_it(name, monkeypatch):
    job = _spec(FOLDER / "jobs" / name)
    original = argparse.ArgumentParser.parse_args
    seen = {}

    def parse_then_stop(self, a=None, namespace=None):
        seen["args"] = original(self, a, namespace)
        raise Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_then_stop)
    assert job["SCRIPT"] == "popqa/scripts/recognize/run.py" and (REPO / job["SCRIPT"]).is_file()
    spec = importlib.util.spec_from_file_location(f"jobspec_{name}", REPO / job["SCRIPT"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(Parsed):
        module.main(job["ARGS"])
    a = seen["args"]
    assert (a.exp, a.model, a.k, a.limit, a.shard) == (SMOKES[name], "qwen3-32b", 8, 5, None)
    assert (FOLDER / "config" / "experiments" / a.exp).is_file() and job["GPU"] == "h200"
