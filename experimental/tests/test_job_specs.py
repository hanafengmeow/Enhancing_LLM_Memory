"""Every experimental job spec's JOB_ARGS goes through its script's own argument parser, exactly as the job would run it
(gpu-jobs, 2026-11-17: `--suffix -read-visible` failed on the cluster because argparse reads a dash-led value as an
option; a value that starts with "-" must be written --opt=value). The parse is stopped before main() does any work."""

import argparse
import importlib.util
import re
import shlex
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1]                 # experimental/
REPO = FOLDER.parent
SPECS = sorted((FOLDER / "jobs").glob("*.job"))


class Parsed(Exception):
    pass


def _spec(path: Path) -> tuple[str, list[str]]:
    text = path.read_text()
    script = re.search(r"^JOB_SCRIPT=(\S+)", text, re.M).group(1)
    args = re.search(r"^JOB_ARGS=\((.*)\)", text, re.M).group(1)
    return script, shlex.split(args)


@pytest.mark.parametrize("spec", SPECS, ids=[s.name for s in SPECS])
def test_job_args_parse(spec, monkeypatch):
    script, args = _spec(spec)
    original = argparse.ArgumentParser.parse_args

    def parse_then_stop(self, a=None, namespace=None):
        original(self, a, namespace)                     # a bad argument exits here (SystemExit: the test fails)
        raise Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_then_stop)
    mod_spec = importlib.util.spec_from_file_location(f"jobspec_{spec.stem}", REPO / script)
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    with pytest.raises(Parsed):
        module.main(args)
