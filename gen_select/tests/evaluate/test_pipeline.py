"""pipeline.py: an evaluate run over the greedy answers and a complete sample run writes every paper's rows (greedy:
one; a sample run: (a) once, (b) and (c) at each k up to its answers), the summary, found and the four figures, and
records its rules; a sample run of another model or papers file, two runs at one temperature and groups that miss a
bin are refused."""

import json

import pandas as pd
import pytest

from gen_select.evaluate import pipeline
from gen_select.evaluate.results import load_paper_values
from gen_select.sample.results import SAMPLES_FILE
from shared_core.authorship.papers import load_papers
from shared_core.common.config import ConfigError, path, runs_dir
from shared_core.common.files import compress_jsonl, sha256_file
from shared_core.common.runs import UpstreamError, write_run_card

TEXTS = ["S. Bree; J. Hollifield", "Suzanne Duijst; Mary Jones", "I do not know."]


def _inputs():
    papers_file = path("data") / "inputs" / "papers_9108.csv"
    ids = [p["paper_id"] for p in load_papers(papers_file)]
    greedy = path("data") / "inputs" / "step1_greedy_test.jsonl"
    greedy.write_text("".join(json.dumps({"paper_id": p, "generated_text": "S. Bree", "finish_reason": "stop"}) + "\n"
                              for p in ids), encoding="utf-8")
    return papers_file, ids


def _sample_run(name, temperature=1.0, model="qwen3-32b", sha=None):
    papers_file, ids = _inputs()
    d = runs_dir("sample") / f"evaluate-{name}"
    d.mkdir(parents=True)
    rows = [{"paper_id": p, "sample_index": j, "batch_index": 0, "batch_seed": 1, "text": t, "finish_reason": "stop",
             "n_tokens": 1, "token_ids": [7], "token_logp": None, "end_logp": None}
            for p in ids for j, t in enumerate(TEXTS)]
    (d / SAMPLES_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    compress_jsonl(d / SAMPLES_FILE)
    write_run_card(d, status="complete", settings={"model": model, "n_samples": 3, "n_papers": len(ids),
                                                   "temperature": temperature, "top_p": None, "top_k": None,
                                                   "papers_sha256": sha or sha256_file(papers_file)})
    return f"sample/evaluate-{name}"


def _exp(tmp_path, runs, **change):
    exp = {"description": "d", "step": "evaluate", "model": "qwen3-32b", "tag": "e", "papers": "papers_9108.csv",
           "greedy_file": "step1_greedy_test.jsonl", "sample_runs": runs, "ks": [1, 3, 5], "n_orders": 4, "seed": 1,
           "n_boot": 50, "ci_level": 0.95, "bins": ["0-2"], "groups": {"cold": ["0-2"]}, "figure_ks": [1, 3], **change}
    f = tmp_path / "evaluate_test.yaml"
    f.write_text(json.dumps(exp), encoding="utf-8")
    return f


def test_an_evaluate_run_writes_values_summary_and_figures(tmp_path):
    run = pipeline.run_evaluate(_exp(tmp_path, [_sample_run("ok")], tag="ok"), workers=2)
    values = load_paper_values(f"evaluate/{run.name}")
    counts = values.groupby(["setting", "way"]).size().to_dict()
    assert counts == {("greedy", "answer"): 3, ("T=1.0", "answer"): 3, ("T=1.0", "pooled"): 6, ("T=1.0", "best"): 6}
    first = values[(values.paper_id == values.paper_id.iloc[0]) & (values.setting == "T=1.0")].set_index(["way", "k"])
    assert first.loc[("pooled", 3), "m"] == 2 and first.loc[("best", 3), "m"] == 1   # all 3 answers: every order gives this
    assert {f.name for f in (run / "figures").iterdir()} == {"pooled.png", "best.png", "cost.png", "found.png", "README.md"}
    summary = pd.read_csv(run / "summary.csv")
    assert set(summary.group) == {"all", "cold", "0-2"}
    card = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert card["status"] == "complete" and {"order_rule", "pool_rule", "best_rule"} <= set(card["settings"])


@pytest.mark.parametrize("make, error", [
    (lambda: [_sample_run("model", model="other")], UpstreamError),
    (lambda: [_sample_run("sha", sha="0" * 64)], UpstreamError),
    (lambda: [_sample_run("t1"), _sample_run("t2")], ConfigError),
])
def test_refusals(tmp_path, make, error):
    with pytest.raises(error):
        pipeline.run_evaluate(_exp(tmp_path, make(), tag="refused"))


def test_groups_must_hold_every_bin(tmp_path):
    with pytest.raises(ConfigError):
        pipeline.load_evaluate_experiment(_exp(tmp_path, ["sample/x"], groups={"cold": []}))
