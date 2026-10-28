"""convert.py: the teammate's format (one line per paper, lists of texts) becomes one sample row per answer, in the
papers file's order, readable by Step 2; a source line that does not fit is refused; the converter's experiment
files (sample_convert_*.yaml) load."""

import gzip
import json

import pytest

from gen_select.common.experiment import EXPERIMENTS_DIR, load_experiment
from gen_select.sample.convert import KEYS, convert_sample
from gen_select.sample.results import iter_samples
from shared_core.authorship.papers import load_papers
from shared_core.common.config import path
from shared_core.common.runs import RunConfigError, read_run_card


def _exp(tmp_path, tag="conv"):
    f = tmp_path / "sample_convert_test.yaml"
    f.write_text(json.dumps({"description": "d", "step": "sample", "model": "qwen3-32b", "tag": tag,
                             "papers": "papers_9108.csv", "source": "a test", "generated_with": "a test",
                             "max_new_tokens": 96, "temperature": 1.0, "top_p": None, "top_k": None}), encoding="utf-8")
    return f


def _source(tmp_path, lines, name="src"):
    d = tmp_path / name
    d.mkdir()
    with gzip.open(d / "chunk_000.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in lines))
    return d


def _ids():
    return [p["paper_id"] for p in load_papers(path("data") / "inputs" / "papers_9108.csv")]


def test_each_answer_becomes_a_row_in_the_papers_order(tmp_path):
    a, b, _ = _ids()
    src = _source(tmp_path, [{"paper_id": b, "texts": ["X. Y", "Q. R; S"], "finish": ["stop", "length"], "n_tokens": [4, 96]},
                             {"paper_id": a, "texts": ["A. B", ""], "finish": ["stop", "stop"], "n_tokens": [4, 1]}])
    run = convert_sample(_exp(tmp_path), src)
    rows = list(iter_samples(f"sample/{run.name}"))
    assert [(r["paper_id"], r["sample_index"], r["text"], r["finish_reason"], r["n_tokens"]) for r in rows] == [
        (a, 0, "A. B", "stop", 4), (a, 1, "", "stop", 1), (b, 0, "X. Y", "stop", 4), (b, 1, "Q. R; S", "length", 96)]
    nulls = ("batch_index", "batch_seed", "token_ids", "token_logp", "end_logp")
    assert all(r[c] is None for r in rows for c in nulls)
    s = read_run_card(run)["settings"]
    assert (s["n_papers"], s["n_samples"], s["source"]) == (2, 2, "a test") and len(s["source_files"]) == 1


@pytest.mark.parametrize("case, message", [("fields", "fields"), ("lengths", "differ in length"),
                                           ("counts", "answer counts"), ("none", "answer counts"),
                                           ("unknown", "not in the papers file"), ("twice", "a second time"),
                                           ("finish", "finish reason")])
def test_a_source_that_does_not_fit_is_refused(tmp_path, case, message):
    a, b, _ = _ids()
    ok = {"paper_id": a, "texts": ["A. B"], "finish": ["stop"], "n_tokens": [4]}
    lines = {"fields": [{**ok, "logprobs": []}],
             "lengths": [{**ok, "n_tokens": [4, 5]}],
             "counts": [ok, {"paper_id": b, "texts": ["A", "B"], "finish": ["stop", "stop"], "n_tokens": [1, 1]}],
             "none": [],
             "unknown": [{**ok, "paper_id": "not-a-paper"}],
             "twice": [ok, ok],
             "finish": [{**ok, "finish": ["abort"]}]}[case]
    with pytest.raises(RunConfigError, match=message):                 # each case its own run: its own check refuses
        convert_sample(_exp(tmp_path, tag=f"conv-{case}"), _source(tmp_path, lines))


def test_every_convert_experiment_file_of_the_folder_loads():
    files = sorted(EXPERIMENTS_DIR.glob("sample_convert_*.yaml"))
    assert files and all(load_experiment(f, "sample", KEYS, ())["source"] for f in files)
