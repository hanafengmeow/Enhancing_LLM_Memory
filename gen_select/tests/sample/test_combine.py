"""combine.py, the design's worked example: a run of 2 answers per paper and one of 3 give 5 per paper, the second
run's answers as sample indices 2..4, every other column kept; runs of another setting, the same base seed, another
paper order, or a single run are refused."""

import json

import pytest

from gen_select.sample.combine import SAME, combine_samples
from gen_select.sample.results import SAMPLES_FILE, iter_samples
from shared_core.common.config import ConfigError, runs_dir
from shared_core.common.files import compress_jsonl
from shared_core.common.runs import RunConfigError, UpstreamError, read_run_card, write_run_card

SETTING = {"model": "qwen3-32b", "papers_file": "p.csv", "papers_sha256": "s", "n_papers": 2, "prompt_sha256": "q",
           "temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_new_tokens": 96, "seed_rule": "r", "batch_size": 128,
           "model_revision": "m", "chat_template_sha256": "c"}
# The keys two runs must share, written out here (not read from SAME), so that a key dropped from SAME fails a test.
MUST_MATCH = ["model", "papers_file", "papers_sha256", "n_papers", "prompt_sha256", "temperature", "top_p", "top_k",
              "max_new_tokens", "seed_rule", "model_revision", "chat_template_sha256"]


def _run(name, n, seed, papers=("p1", "p2"), card=None, **change):
    d = runs_dir("sample") / name
    d.mkdir(parents=True)
    rows = [{"paper_id": p, "sample_index": j, "batch_index": 0, "batch_seed": seed, "text": f"{name} {p} {j}",
             "finish_reason": "stop", "n_tokens": 1, "token_ids": [j], "token_logp": [-1.0], "end_logp": None}
            for p in papers for j in range(n)]
    (d / SAMPLES_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    compress_jsonl(d / SAMPLES_FILE)
    write_run_card(d, status="complete", settings={**SETTING, "n_samples": n, "seed": seed, **change}, **(card or {}))
    return f"sample/{name}"


def _exp(tmp_path, runs, tag):
    f = tmp_path / "sample_combine_test.yaml"
    f.write_text(json.dumps({"description": "d", "step": "sample", "model": "qwen3-32b", "tag": tag, "runs": runs}),
                 encoding="utf-8")
    return f


def test_the_second_runs_answers_follow_the_first_runs(tmp_path):
    run = combine_samples(_exp(tmp_path, [_run("c30", 2, 42), _run("c40", 3, 43)], "c70"))
    rows = list(iter_samples(f"sample/{run.name}"))
    assert [(r["paper_id"], r["sample_index"], r["text"]) for r in rows[:5]] == [
        ("p1", 0, "c30 p1 0"), ("p1", 1, "c30 p1 1"), ("p1", 2, "c40 p1 0"), ("p1", 3, "c40 p1 1"), ("p1", 4, "c40 p1 2")]
    assert len(rows) == 10 and rows[2]["batch_seed"] == 43 and rows[2]["token_ids"] == [0]
    s = read_run_card(run)["settings"]
    assert s["n_samples"] == 5 and [c["first_index"] for c in s["combined_from"]] == [0, 2]
    assert [c["batch_size"] for c in s["combined_from"]] == [128, 128] and s["batch_size"] == 128
    assert len(read_run_card(run)["inputs"]) == 2


@pytest.mark.parametrize("case, error", [("seed", UpstreamError), ("order", RunConfigError), ("one", ConfigError),
                                         ("shard", UpstreamError)])
def test_runs_that_cannot_be_one_run_are_refused(tmp_path, case, error):
    a = _run(f"a-{case}", 2, 42)
    b = {"seed": lambda: _run(f"b-{case}", 3, 42),
         "order": lambda: _run(f"b-{case}", 3, 43, papers=("p2", "p1")),
         "shard": lambda: _run(f"b-{case}", 3, 43, card={"shard": {"k": 1, "n": 4}}),
         "one": lambda: None}[case]()
    with pytest.raises(error):
        combine_samples(_exp(tmp_path, [a] if b is None else [a, b], f"bad-{case}"))


@pytest.mark.parametrize("key", MUST_MATCH)
def test_runs_of_another_setting_are_refused(tmp_path, key):
    assert key in SAME
    a, b = _run(f"set-a-{key}", 2, 42), _run(f"set-b-{key}", 3, 43, **{key: "other"})
    with pytest.raises(UpstreamError):
        combine_samples(_exp(tmp_path, [a, b], f"set-{key}"))


def test_runs_of_another_model_than_the_experiment_file_names_are_refused(tmp_path):
    a, b = _run("model-a", 2, 42, model="other"), _run("model-b", 3, 43, model="other")
    with pytest.raises(UpstreamError):
        combine_samples(_exp(tmp_path, [a, b], "model-other"))
