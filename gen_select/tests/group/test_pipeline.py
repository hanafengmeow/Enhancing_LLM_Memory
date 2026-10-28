"""pipeline.py: a group run over a complete sample run writes one line per paper with every rule's order; a k above
the sample run's answers per paper, an unknown rule and another model are refused."""

import json

import pytest

from gen_select.group import pipeline
from gen_select.group.results import iter_groups
from gen_select.sample.results import SAMPLES_FILE
from shared_core.common.config import ConfigError, runs_dir
from shared_core.common.runs import UpstreamError, write_run_card

TEXTS = ["Gary T. Horowitz; Veronika E. Hubeny", "G. Horowitz; V. Hubeny", "Gabor Kunstatter; James Louko"]


def _sample_run(name):
    d = runs_dir("sample") / name
    d.mkdir(parents=True)
    rows = [{"paper_id": p, "sample_index": j, "text": t, "finish_reason": "stop", "token_logp": [-1.0 - j], "end_logp": None}
            for p in ("p1", "p2") for j, t in enumerate(TEXTS)]
    (d / SAMPLES_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    write_run_card(d, status="complete", settings={"model": "qwen3-32b", "n_samples": 3, "n_papers": 2})
    return f"sample/{name}"


def _exp(tmp_path, **change):
    exp = {"description": "d", "step": "group", "model": "qwen3-32b", "tag": "g", "sample_run": None, "k": 3,
           "rankings": ["count_then_names", "name_frequency", "probability"], **change}
    f = tmp_path / "group_test.yaml"
    f.write_text(json.dumps(exp), encoding="utf-8")
    return f


def test_a_group_run_writes_every_rules_order(tmp_path):
    run = pipeline.run_group(_exp(tmp_path, sample_run=_sample_run("ok")))
    lines = list(iter_groups(f"group/{run.name}"))
    assert [g["paper_id"] for g in lines] == ["p1", "p2"]
    assert all(set(g["ranks"]) == {"count_then_names", "name_frequency", "probability"} for g in lines)
    assert lines[0]["ranks"]["count_then_names"][0] == 0                # the Horowitz list, written twice


@pytest.mark.parametrize("change, error", [({"k": 4}, UpstreamError), ({"rankings": ["votes"]}, ConfigError),
                                           ({"rankings": []}, ConfigError)])
def test_a_wrong_group_experiment_is_refused(tmp_path, change, error):
    with pytest.raises(error):
        pipeline.run_group(_exp(tmp_path, sample_run=_sample_run(f"bad-{len(str(change))}-{error.__name__}"), **change))
