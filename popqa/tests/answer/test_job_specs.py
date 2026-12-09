"""Every job spec of popqa/jobs/ goes through its script's own argument parser exactly as the job would run it (as
starts_choice/tests/answer/test_job_specs.py; a value that starts with "-" must be written --opt=value); the parse is
stopped before main() does any work. Also: each spec names a script and an experiment file that exist, and the smoke
specs of the forced starts, the direct answer and the four sampling temperatures take the same 200 texts on
an H200."""

import argparse
import importlib.util
import re
import shlex
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[2]                 # popqa/
REPO = FOLDER.parent
SPECS = sorted((FOLDER / "jobs").glob("*.job"))


class Parsed(Exception):
    pass


def _spec(path: Path) -> dict:
    text = path.read_text()
    out = {k: re.search(rf"^JOB_{k}=(\S+)", text, re.M).group(1) for k in ("SCRIPT", "GPU", "HOURS", "NAME")}
    return {**out, "ARGS": shlex.split(re.search(r"^JOB_ARGS=\((.*)\)", text, re.M).group(1))}


def test_the_specs_are_the_smoke_runs():
    assert [s.name for s in SPECS] == ["answer_starts_all_smoke.job", "greedy_all_smoke.job",
                                       *(f"greedy_prompt_{p}_smoke.job" for p in ("combined_outside", "combined", "elm", "mallen")),
                                       *(f"sample_t{t}_n100_smoke.job" for t in ("07", "10", "13", "16"))]


@pytest.mark.parametrize("spec", SPECS, ids=[s.name for s in SPECS])
def test_job_args_parse(spec, monkeypatch):
    job = _spec(spec)
    original = argparse.ArgumentParser.parse_args
    seen = {}

    def parse_then_stop(self, a=None, namespace=None):
        seen["args"] = original(self, a, namespace)      # a bad argument exits here (SystemExit: the test fails)
        raise Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_then_stop)
    assert (REPO / job["SCRIPT"]).is_file()
    mod_spec = importlib.util.spec_from_file_location(f"jobspec_{spec.stem}", REPO / job["SCRIPT"])
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    with pytest.raises(Parsed):
        module.main(job["ARGS"])
    assert (FOLDER / "config" / "experiments" / seen["args"].exp).is_file()
    assert seen["args"].limit == 200 and seen["args"].shard is None and job["GPU"] == "h200"
