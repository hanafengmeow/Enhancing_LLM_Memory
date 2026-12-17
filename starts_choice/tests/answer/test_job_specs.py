"""Every job spec of starts_choice/jobs/ goes through its script's own argument parser, exactly as the job would run it
(a value that starts with "-" must be written --opt=value; experimental/tests/test_job_specs.py, gpu-jobs 2026-11-17).
The parse is stopped before main() does any work. Also: each spec names a script and an experiment file that exist,
and the specs are the 40 shards of the answer run of all papers and its smoke test, the 24 shards of the choice
question over all lists and its smoke test, the 8 shards of the choice question over the menu of 8, and the smoke
tests of the names question on Qwen3-32B, one a group (the spellings of the first 8, the first 16 and all 32 starts;
the user, 2026-12-09; no 72B spec: gpu-jobs submits those jobs itself)."""

import argparse
import importlib.util
import json
import re
import shlex
from pathlib import Path

import pytest

from shared_core.common.shards import take_shard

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
CHOOSE_SHARDS = 24
FIRST8_SHARDS = 8


def test_there_are_the_shard_specs_and_the_smoke_test():
    assert sorted(s.name for s in SPECS) == sorted([*(f"answer_starts_all_v3_s{i}of{SHARDS}.job" for i in range(1, SHARDS + 1)),
                                                    "answer_starts_all_v3_smoke.job", "choose_starts_all_v3_smoke.job",
                                                    "choose_names_first8_v3_smoke.job", "choose_names_first16_v3_smoke.job", "choose_names_all_v3_smoke.job",
                                                    "choose_names_first8_v3_smoke2.job", "choose_names_first16_v3_smoke2.job", "choose_names_all_v3_smoke2.job",
                                                    "recognize_binary_smoke.job", "recognize_comparative_smoke.job",
                                                    *(f"choose_starts_all_v3_s{i}of{CHOOSE_SHARDS}.job" for i in range(1, CHOOSE_SHARDS + 1)),
                                                    *(f"choose_starts_first8_v3_s{i}of{FIRST8_SHARDS}.job" for i in range(1, FIRST8_SHARDS + 1))])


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


@pytest.mark.parametrize("stem, n, name", [("choose_starts_all_v3", CHOOSE_SHARDS, "starts-choice-choose"),
                                           ("choose_starts_first8_v3", FIRST8_SHARDS, "starts-choice-first8")])
def test_the_choose_specs_are_the_shards_of_one_run_on_an_h200(stem, n, name):
    """Every paper is asked once: the specs of a run name the shards 1/n .. n/n of one experiment file, 2 hours each."""
    from shared_core.common.shards import parse_shard
    jobs = {s.name: _spec(s) for s in SPECS}
    shards = []
    for i in range(1, n + 1):
        job = jobs[f"{stem}_s{i}of{n}.job"]
        assert (job["SCRIPT"], job["GPU"], job["HOURS"], job["NAME"]) == \
            ("starts_choice/scripts/choose/run.py", "h200", "2", f"{name}-s{i}of{n}")
        assert job["ARGS"][:2] == ["--exp", f"{stem}.yaml"] and len(job["ARGS"]) == 3
        shards.append(parse_shard(job["ARGS"][2].removeprefix("--shard=")))
    assert shards == [(i, n) for i in range(1, n + 1)]


def test_the_choose_smoke_test_takes_five_papers():
    jobs = {s.name: _spec(s) for s in SPECS}
    smoke = jobs["choose_starts_all_v3_smoke.job"]
    assert (smoke["SCRIPT"], smoke["GPU"], smoke["ARGS"]) == ("starts_choice/scripts/choose/run.py", "h200", ["--exp", "choose_starts_all_v3.yaml", "--limit=5"])


@pytest.mark.parametrize("stem, name", [("choose_names_first8_v3", "starts-choice-names-first8-smoke"),
                                        ("choose_names_first16_v3", "starts-choice-names-first16-smoke"),
                                        ("choose_names_all_v3", "starts-choice-names-all-smoke")])
def test_the_names_smoke_tests_take_20_papers_over_all_citation_bins(stem, name):
    job = _spec(FOLDER / "jobs" / f"{stem}_smoke.job")
    assert (job["SCRIPT"], job["GPU"], job["HOURS"], job["NAME"]) == ("starts_choice/scripts/choose/run.py", "h200", "1", name)
    assert job["ARGS"] == ["--exp", f"{stem}.yaml", "--shard=215/455", f"--tag={stem.removeprefix('choose_').removesuffix('_v3')}-v3-p2".replace("names_", "names-")]
    rows = [json.loads(l) for f in ("build", "tune", "test")
            for l in (FOLDER / "data" / "inputs" / f"papers_{f}_v3.jsonl").read_text(encoding="utf-8").split("\n") if l]
    sample = take_shard(rows, (215, 455))
    assert len(sample) == 20 and len({r["citation_bin"] for r in sample}) == 13   # the user, 2026-12-09


@pytest.mark.parametrize("stem", ["choose_names_first8_v3", "choose_names_first16_v3", "choose_names_all_v3"])
def test_the_second_names_smoke_tests_take_20_other_papers_over_all_citation_bins(stem):
    """The user, 2026-12-09: smoke-test 40 papers. The second spec takes shard 221 of 455, 20 papers of all 13 bins,
    none of them in shard 215's; the same tag as the first spec's prompt-v2 run."""
    job, first = _spec(FOLDER / "jobs" / f"{stem}_smoke2.job"), _spec(FOLDER / "jobs" / f"{stem}_smoke.job")
    assert job["ARGS"] == [a.replace("--shard=215/455", "--shard=221/455") for a in first["ARGS"]] and job["GPU"] == "h200"
    rows = [json.loads(l) for f in ("build", "tune", "test")
            for l in (FOLDER / "data" / "inputs" / f"papers_{f}_v3.jsonl").read_text(encoding="utf-8").split("\n") if l]
    second, first_ids = take_shard(rows, (221, 455)), {r["paper_id"] for r in take_shard(rows, (215, 455))}
    assert len(second) == 20 and len({r["citation_bin"] for r in second}) == 13 and not first_ids & {r["paper_id"] for r in second}
