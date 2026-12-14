"""The score experiment files of analysis/config/experiments/: every one loads with every key checked; the steering
files (BiPO's 14 test runs, CAA's one) name the test part, the same_run baseline and the bootstrap of the other score
files; each BiPO file names one test answers run of bipo/ (its card is in git) and the pushed setting that card gives;
CAA's names a copy the manifest lists."""

import csv
from pathlib import Path

import pytest
from shared_core.common.runs import read_run_card

from analysis.common.experiment import EXPERIMENTS_DIR
from analysis.score.pipeline import load_score_experiment

REPO = Path(__file__).resolve().parents[3]
FILES = sorted(EXPERIMENTS_DIR.glob("score_*.yaml"))
BIPO_FILES = [f for f in FILES if f.name.startswith("score_bipo_test_")]
BIPO_RUNS = REPO / "bipo" / "data" / "runs"
TABLE = {"folder": "starts_choice", "inputs": ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"]}


def test_every_score_experiment_file_loads():
    exps = [load_score_experiment(f) for f in FILES]
    assert len({(e["model"], e["tag"]) for e in exps}) == len(exps)   # no two files write the same run folder
    steering = [e for e in exps if e["source"]["kind"] in ("bipo_answers", "caa_answers")]
    assert len(BIPO_FILES) == 14 and len(steering) == 15               # BiPO's test runs and CAA's one
    reference = load_score_experiment("score_lists_all_v3.yaml")       # the intervals of every comparison are made alike
    assert all((e["bootstrap_n"], e["bootstrap_level"], e["seed"]) == (reference["bootstrap_n"], reference["bootstrap_level"], reference["seed"])
               for e in steering)


@pytest.mark.parametrize("file", BIPO_FILES, ids=lambda f: f.stem)
def test_a_bipo_file_names_one_test_run_and_its_pushed_setting(file):
    """The pushed setting's id is bipo-ep<epoch>-m<strength> (bipo.tune.settings.Setting.id: epoch 20 at strength 0.5
    is bipo-ep20-m0.5, at strength 2 bipo-ep20-m2), read from the card of the run the file names."""
    exp = load_score_experiment(file)
    source = exp["source"]
    assert (exp["model"], exp["papers"], exp["baseline"]) == ("qwen3-32b", "test", {"kind": "same_run"})
    assert source["kind"] == "bipo_answers" and source["folder"] == "bipo" and source["paper_table"] == TABLE
    card = read_run_card(BIPO_RUNS / source["answers_run"])
    s = card["settings"]
    assert card["status"] == "complete" and (s["kind"], s["part"], s["model"], s["shard"]) == ("answers", "test", "qwen3-32b", None)
    assert source["setting"] == f"bipo-ep{s['epochs'][0]}-m{s['multipliers'][0]:g}" and source["baseline_setting"] == "baseline"
    assert len(s["epochs"]) == 1 and len(s["multipliers"]) == 1 and card["written"]["tune"] == (2 + s["n_random"]) * s["n_papers"]
    name = card["run_id"].split("_", 2)[2]                             # test-verbatim-L24
    assert exp["tag"] == f"bipo-{name}" and file.name == f"score_bipo_{name.replace('-', '_')}.yaml"


def test_every_bipo_test_run_has_its_file():
    runs = sorted(d.name for d in (BIPO_RUNS / "tune").iterdir()
                  if "_test-" in d.name and (read_run_card(d) or {}).get("settings", {}).get("kind") == "answers")
    named = sorted(load_score_experiment(f)["source"]["answers_run"].split("/")[1] for f in BIPO_FILES)
    assert named == runs and len(runs) == 14


def test_caa_s_file_names_a_copy_the_manifest_lists():
    exp = load_score_experiment("score_caa_test_full2_knr_L24.yaml")
    source = exp["source"]
    assert (exp["tag"], exp["papers"], exp["baseline"]) == ("caa-test-full2-knr-L24", "test", {"kind": "same_run"})
    assert source["kind"] == "caa_answers" and source["paper_table"] == TABLE and source["baseline_setting"] == "baseline"
    assert source["setting"] == "real-c1-mean-L24-a0.1544-p1gen-plus"
    with open(REPO / "analysis" / "data" / "inputs" / "manifest.csv", newline="", encoding="utf-8") as f:
        listed = {r["file"]: r["source"] for r in csv.DictReader(f)}
    assert listed[source["input"]] == "data/runs/steer/2026-10-22_qwen3-32b_test_full2_knr_L24/answers.jsonl.gz"
