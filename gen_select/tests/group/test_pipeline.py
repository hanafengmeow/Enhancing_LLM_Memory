"""pipeline.py: a group run over a complete sample run writes one line per paper with every rule's order (the lists'
and the people's) and records its rules and input; a k above the sample run's answers per paper, an unknown rule,
another model, a sample run whose papers do not match its card and a rule that reads log p (the lists' or the
people's) on a sample run without log p are refused."""

import json
import types

import pytest

from gen_select.common import fetch
from gen_select.group import pipeline
from gen_select.group.results import iter_groups
from gen_select.sample.results import SAMPLES_FILE
from shared_core.common.answer_runs.rows import RowSchemaError
from shared_core.common.config import ConfigError, runs_dir
from shared_core.common.files import compress_jsonl, sha256_file
from shared_core.common.runs import RunConfigError, UpstreamError, write_run_card

TEXTS = ["Gary T. Horowitz; Veronika E. Hubeny", "G. Horowitz; V. Hubeny", "Gabor Kunstatter; James Louko"]


def card_settings(run):
    return json.loads((run / "run.json").read_text(encoding="utf-8"))["settings"]


def _sample_run(name, model="qwen3-32b", n_papers=2, logp=-1.0):
    d = runs_dir("sample") / name
    d.mkdir(parents=True)
    rows = [{"paper_id": p, "sample_index": j, "batch_index": 0, "batch_seed": 1, "text": t, "finish_reason": "stop",
             "n_tokens": 1, "token_ids": [7 + j], "token_logp": None if logp is None else [logp - j], "end_logp": None}
            for p in ("p1", "p2") for j, t in enumerate(TEXTS)]
    (d / SAMPLES_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    compress_jsonl(d / SAMPLES_FILE)                                      # as the sample step leaves it
    write_run_card(d, status="complete", settings={"model": model, "n_samples": 3, "n_papers": n_papers})
    return f"sample/{name}"


def _exp(tmp_path, **change):
    exp = {"description": "d", "step": "group", "model": "qwen3-32b", "tag": "g", "sample_run": None, "k": 3,
           "rankings": ["count_then_names", "name_frequency", "probability", "total_probability"],
           "people_rankings": ["answer_count", "total_probability"], **change}
    f = tmp_path / "group_test.yaml"
    f.write_text(json.dumps(exp), encoding="utf-8")
    return f


def test_a_group_run_writes_every_rules_order(tmp_path):
    run = pipeline.run_group(_exp(tmp_path, sample_run=_sample_run("ok")))
    lines = list(iter_groups(f"group/{run.name}"))
    assert (run / "groups.jsonl.gz").exists() and not (run / "groups.jsonl").exists()   # compressed last
    assert [g["paper_id"] for g in lines] == ["p1", "p2"]
    assert all(set(g["ranks"]) == {"count_then_names", "name_frequency", "probability", "total_probability"}
               for g in lines)
    assert lines[0]["ranks"]["count_then_names"][0] == 0                # the Horowitz list, written twice
    # answers 0, 1, 2 have total log p -1, -2, -3: the Horowitz list log(e^-1 + e^-2) first, by either probability
    assert lines[0]["ranks"]["total_probability"] == [0, 1]
    assert all(set(g["people_ranks"]) == {"answer_count", "total_probability"} for g in lines)
    assert lines[0]["people_ranks"]["answer_count"] == [0, 1, 2, 3]     # Horowitz, Hubeny (2 answers), then the others
    assert lines[0]["people_ranks"]["total_probability"] == [0, 1, 2, 3]
    assert card_settings(run)["people_rankings"] == ["answer_count", "total_probability"]
    card = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert {"people_rule", "list_rule", "tie_rule"} <= set(card["settings"])
    assert card["inputs"][0]["sha256"] == sha256_file(runs_dir("sample") / "ok" / (SAMPLES_FILE + ".gz"))


@pytest.mark.parametrize("case, change, sample, error", [
    ("k", {"k": 4}, {}, UpstreamError),
    ("rule", {"rankings": ["votes"]}, {}, ConfigError),
    ("norules", {"rankings": []}, {}, ConfigError),
    ("peoplerule", {"people_rankings": ["count_then_names"]}, {}, ConfigError),       # a rule of the lists
    ("peopletwice", {"people_rankings": ["answer_count", "answer_count"]}, {}, ConfigError),
    ("peoplenologp", {"rankings": ["count_then_names"], "people_rankings": ["total_probability"]}, {"logp": None},
     UpstreamError),
    ("totalnologp", {"rankings": ["total_probability"], "people_rankings": []}, {"logp": None}, UpstreamError),
    ("model", {}, {"model": "qwen3-8b"}, UpstreamError),
    ("papers", {}, {"n_papers": 3}, RunConfigError),
    ("nologp", {}, {"logp": None}, UpstreamError),
])
def test_a_wrong_group_experiment_or_upstream_is_refused(tmp_path, case, change, sample, error):
    ref = _sample_run(f"bad-{case}", **sample)
    with pytest.raises(error):
        pipeline.run_group(_exp(tmp_path, sample_run=ref, tag=f"bad-{case}", **change))
    if case.endswith("nologp"):                           # refused before the run folder is made, not at the first paper
        assert not list(runs_dir("group").glob(f"*_bad-{case}"))


def test_no_peoples_rule_and_the_count_rules_need_no_log_p(tmp_path):
    run = pipeline.run_group(_exp(tmp_path, sample_run=_sample_run("counts-only", logp=None), tag="counts-only",
                                  rankings=["count_then_names"], people_rankings=["answer_count"]))
    line = next(iter_groups(f"group/{run.name}"))
    assert line["people_ranks"] == {"answer_count": [0, 1, 2, 3]} and line["lists"][0]["total_logp"] is None
    run = pipeline.run_group(_exp(tmp_path, sample_run="sample/counts-only", tag="no-people",
                                  rankings=["count_then_names"], people_rankings=[]))
    assert next(iter_groups(f"group/{run.name}"))["people_ranks"] == {}


def test_a_group_line_with_an_extra_field_is_never_written(tmp_path, monkeypatch):
    line = pipeline.group_line
    monkeypatch.setattr(pipeline, "group_line", lambda *a: {**line(*a), "votes": 1})
    with pytest.raises(RowSchemaError):
        pipeline.run_group(_exp(tmp_path, sample_run=_sample_run("extra"), tag="extra"))


def test_a_sample_run_whose_answers_are_not_here_is_fetched_and_refused_when_the_fetch_fails(tmp_path, monkeypatch):
    ref = _sample_run("not-fetched")
    (runs_dir("sample") / "not-fetched" / (SAMPLES_FILE + ".gz")).unlink()       # on Hugging Face only, not fetched
    calls = []
    monkeypatch.setattr(fetch.subprocess, "run", lambda cmd: calls.append(cmd) or types.SimpleNamespace(returncode=1))
    with pytest.raises(UpstreamError, match="fetch from Hugging Face failed"):
        pipeline.run_group(_exp(tmp_path, sample_run=ref, tag="not-fetched", rankings=["count_then_names"]))
    assert calls and calls[0][-1] == ref and not list(runs_dir("group").glob("*_not-fetched"))
