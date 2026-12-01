"""Every job spec of starts_choice/jobs/ goes through its script's own argument parser, exactly as the job would run it
(a value that starts with "-" must be written --opt=value; experimental/tests/test_job_specs.py, gpu-jobs 2026-11-17).
The parse is stopped before main() does any work. Also: each spec names a script and an experiment file that exist,
and the specs are the 40 shards of the answer run of all papers, its smoke test, and the smoke test of the choice
question (its shards are written once the smoke test has given its speed)."""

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


SHARDS = 40


def test_there_are_the_shard_specs_and_the_smoke_test():
    assert sorted(s.name for s in SPECS) == sorted([*(f"answer_starts_all_v3_s{i}of{SHARDS}.job" for i in range(1, SHARDS + 1)),
                                                    "answer_starts_all_v3_smoke.job", "choose_starts_all_v3_smoke.job"])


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


def test_the_answer_specs_are_the_shards_of_one_run_on_an_h200_and_the_smoke_test_takes_five_papers():
    from shared_core.common.shards import parse_shard
    jobs = {s.name: _spec(s) for s in SPECS}
    shards = []
    for i in range(1, SHARDS + 1):
        job = jobs[f"answer_starts_all_v3_s{i}of{SHARDS}.job"]
        assert (job["SCRIPT"], job["GPU"], job["HOURS"], job["NAME"]) == \
            ("starts_choice/scripts/answer/run.py", "h200", "2", f"starts-choice-all-s{i}of{SHARDS}")
        assert job["ARGS"][:2] == ["--exp", "answer_starts_all_v3.yaml"] and len(job["ARGS"]) == 3
        shards.append(parse_shard(job["ARGS"][2].removeprefix("--shard=")))
    assert shards == [(i, SHARDS) for i in range(1, SHARDS + 1)]           # every shard once: every paper answered once
    smoke = jobs["answer_starts_all_v3_smoke.job"]
    assert (smoke["SCRIPT"], smoke["GPU"], smoke["HOURS"]) == ("starts_choice/scripts/answer/run.py", "h200", "1")
    assert smoke["ARGS"] == ["--exp", "answer_starts_all_v3.yaml", "--limit=5", "--tag=starts-only-v3"]
