"""pipeline.py: a greedy run writes one greedy answer per paper and nothing else."""

import json

import pytest

pytest.importorskip("torch")

from gen_select.common.experiment import EXPERIMENTS_DIR  # noqa: E402
from gen_select.greedy import pipeline  # noqa: E402
from gen_select.greedy.results import GREEDY_FILE  # noqa: E402
from shared_core.common.files import read_jsonl  # noqa: E402
from shared_core.common.runs import read_run_card  # noqa: E402

EXP = dict(description="test", step="greedy", model="qwen3-32b", tag="g", papers="papers_9108.csv", batch_size=2,
           max_new_tokens=6)


def test_a_greedy_run_writes_one_greedy_answer_per_paper_only(tmp_path, tiny_model, tokenizer):
    f = tmp_path / "greedy_test.yaml"
    f.write_text(json.dumps(EXP), encoding="utf-8")                      # JSON is YAML
    run = pipeline.run_greedy(f, model=tiny_model, tokenizer=tokenizer)
    assert read_run_card(run)["written"] == {"greedy": 3} and len(read_jsonl(run / GREEDY_FILE)) == 3
    assert [f.name for f in run.iterdir() if "jsonl" in f.name] == [GREEDY_FILE]
    assert all(r["n_tokens"] <= 6 for r in read_jsonl(run / GREEDY_FILE))


def test_a_greedy_run_takes_max_new_tokens_from_its_experiment_file(tmp_path, tiny_model, tokenizer):
    f = tmp_path / "greedy_short.yaml"
    f.write_text(json.dumps({**EXP, "tag": "short", "max_new_tokens": 2}), encoding="utf-8")
    run = pipeline.run_greedy(f, model=tiny_model, tokenizer=tokenizer)
    assert max(r["n_tokens"] for r in read_jsonl(run / GREEDY_FILE)) <= 2


def test_every_greedy_experiment_file_of_the_folder_loads():
    files = sorted(EXPERIMENTS_DIR.glob("greedy_*.yaml"))
    assert files and all(pipeline.load_experiment(f, "greedy", pipeline.KEYS, pipeline.POSITIVE_INTS) for f in files)


def test_a_greedy_experiment_file_with_a_sampling_key_is_refused(tmp_path):
    f = tmp_path / "greedy_bad.yaml"
    f.write_text(json.dumps({**EXP, "temperature": 0.7}), encoding="utf-8")
    with pytest.raises(ValueError):                    # the loader alone: no test can reach a real model load
        pipeline.load_experiment(f, "greedy", pipeline.KEYS, pipeline.POSITIVE_INTS)
