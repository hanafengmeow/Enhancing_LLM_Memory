"""Every job spec of popqa/jobs/ goes through its script's own argument parser exactly as the job would run it (as
starts_choice/tests/answer/test_job_specs.py; a value that starts with "-" must be written --opt=value); the parse is
stopped before main() does any work. Also: each spec names a script and an experiment file that exist, and the smoke
specs of the forced starts, the direct answer and the four sampling temperatures take the same 200 texts on
an H200; the choose step has no --limit, so its smoke spec takes shard 1 of 93 (201 texts) of the full run's file; the
recognize step's two smoke specs take the design's smoke size, --limit 5 (design 2026-12-16_name_selection_ab.md
section 9; their own arguments are checked in tests/recognize/test_job_specs.py)."""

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


SMOKES = ["answer_starts_all_smoke.job", "greedy_all_smoke.job",
          *(f"greedy_prompt_{p}_smoke.job" for p in ("combined_outside", "combined", "elm", "mallen")),
          *(f"sample_t{t}_n100_smoke.job" for t in ("07", "10", "13", "16"))]
SHARD_SMOKES = {"choose_starts_all_smoke.job": "1/93"}      # a step without --limit: one thin shard of the full run
LIMIT5_SMOKES = ["recognize_binary_smoke.job", "recognize_comparative_smoke.job"]   # the recognize step: 5 texts
FULL = {"greedy_all": 4, "answer_starts_all": 20, "choose_starts_all": 20,
        **{f"sample_t{t}_n100": 20 for t in ("07", "10", "13", "16")}}


def test_the_specs_are_the_smoke_runs_and_the_shards_of_the_full_runs():
    want = SMOKES + list(SHARD_SMOKES) + LIMIT5_SMOKES + [f"{stem}_s{k}of{n}.job" for stem, n in FULL.items()
                                                          for k in range(1, n + 1)]
    assert sorted(s.name for s in SPECS) == sorted(want)


def test_the_shards_of_each_full_run_cover_every_text_once():
    """Each full run's specs name its experiment file and shards 1..N of N once (every text in exactly one shard)."""
    for stem, n in FULL.items():
        specs = [_spec(FOLDER / "jobs" / f"{stem}_s{k}of{n}.job") for k in range(1, n + 1)]
        assert all(s["ARGS"][:2] == ["--exp", f"{stem}.yaml"] and s["GPU"] == "h200" for s in specs)
        assert [s["ARGS"][2] for s in specs] == [f"--shard={k}/{n}" for k in range(1, n + 1)]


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
    args = seen["args"]
    if spec.name in SHARD_SMOKES:
        assert args.shard == SHARD_SMOKES[spec.name] and not hasattr(args, "limit") and job["GPU"] == "h200"
        return
    if spec.name in LIMIT5_SMOKES:
        assert (args.limit, args.shard, job["GPU"]) == (5, None, "h200")
        return
    smoke = spec.name in SMOKES
    assert (getattr(args, "limit", None), args.shard is None) == ((200, True) if smoke else (None, False)) and job["GPU"] == "h200"
