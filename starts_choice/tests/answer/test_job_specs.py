"""Every job spec of starts_choice/jobs/ goes through its script's own argument parser, exactly as the job would run it
(a value that starts with "-" must be written --opt=value; experimental/tests/test_job_specs.py, gpu-jobs 2026-11-17).
The parse is stopped before main() does any work. Also: each spec names a script and an experiment file that exist,
and the four answer specs are the four shards of one run."""

import argparse
import importlib.util
import re
import shlex
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/
REPO = FOLDER.parent
SPECS = sorted((FOLDER / "jobs").glob("*.job"))


class Parsed(Exception):
    pass


def _spec(path: Path) -> dict:
    text = path.read_text()
    out = {k: re.search(rf"^JOB_{k}=(\S+)", text, re.M).group(1) for k in ("SCRIPT", "GPU", "HOURS", "NAME")}
    return {**out, "ARGS": shlex.split(re.search(r"^JOB_ARGS=\((.*)\)", text, re.M).group(1))}


def test_there_are_the_five_specs():
    assert [s.name for s in SPECS] == [*(f"answer_test_v3_s{i}of4.job" for i in (1, 2, 3, 4)), "evaluate_test_v3.job"]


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


def test_the_answer_specs_are_the_four_shards_on_an_h200_and_the_evaluate_spec_is_a_cpu_job():
    from shared_core.common.shards import parse_shard
    jobs = {s.name: _spec(s) for s in SPECS}
    shards = []
    for i in (1, 2, 3, 4):
        job = jobs[f"answer_test_v3_s{i}of4.job"]
        assert (job["SCRIPT"], job["GPU"], job["HOURS"], job["NAME"]) == \
            ("starts_choice/scripts/answer/run.py", "h200", "3", f"starts-choice-answer-s{i}of4")
        assert job["ARGS"][:2] == ["--exp", "answer_test_v3.yaml"]
        shards.append(parse_shard(job["ARGS"][2].removeprefix("--shard=")))
    assert shards == [(1, 4), (2, 4), (3, 4), (4, 4)]
    ev = jobs["evaluate_test_v3.job"]
    assert (ev["SCRIPT"], ev["GPU"], ev["HOURS"], ev["ARGS"]) == \
        ("starts_choice/scripts/evaluate/run.py", "none", "2", ["--exp", "evaluate_test_v3.yaml"])
