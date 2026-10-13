"""The entry points of the filter scripts (elm.stages.filter.pipeline), without a GPU or the network."""

import json

import pytest

from elm.common import runs
from elm.common.config import ConfigError, prepared_dir
from elm.stages.filter import pipeline
from elm.stages.filter.results import GROUPS_FILE, MC_FILE

pytestmark = pytest.mark.skipif(not (prepared_dir() / "papers_9108.csv").exists(),
                                reason="data/prepared is empty: run scripts/prepare/build_questions.py first")


def test_run_local_with_a_models_yaml_name(tiny_model, tokenizer, tmp_dir, monkeypatch):
    import elm.llm.local
    loaded = []
    monkeypatch.setattr(elm.llm.local, "load_model", lambda hf_id: loaded.append(hf_id) or (tiny_model, tokenizer))
    exp = "config/experiments/filter_cluster_full.yaml"
    out = pipeline.run_local(model="qwen3-0.6b", limit=2, run_dir=str(tmp_dir), modes=["random_field"],
                             n_shuffles=2, experiment=exp)
    assert loaded == ["Qwen/Qwen3-0.6B"]
    card = runs.read_run_card(out)
    assert card["model"] == "Qwen/Qwen3-0.6B" and card["status"] == "complete" and card["settings"]["n_shuffles"] == 2
    assert card["experiment"]["file"] == exp and len(card["experiment"]["sha256"]) == 64
    assert (out / GROUPS_FILE).exists()
    assert len([json.loads(x) for x in (out / MC_FILE).read_text().splitlines()]) == 2 * 2


def test_run_openrouter_refuses_models_without_an_openrouter_id():
    with pytest.raises(ConfigError, match="no openrouter_id"):
        pipeline.run_openrouter(["qwen3-0.6b"])                  # stops before any network call
    with pytest.raises(ConfigError, match="unknown model"):
        pipeline.run_openrouter(["qwen/qwen3-32b"])              # an OpenRouter id is not a model name
    with pytest.raises(ConfigError, match="at least one model"):
        pipeline.run_openrouter([])


def test_summarize_one_run(tmp_dir, capsys):
    from elm.stages.filter.runner import run_filter

    class AlwaysA:
        name = "fake-always-a"

        def mc(self, q):
            return {"probs": None, "chosen": "A", "answer_text": "A"}

        def open(self, title, year):
            return ""

    run_filter(AlwaysA(), tmp_dir, limit=2, modes=["random_field"])
    assert pipeline.summarize(str(tmp_dir)) == [tmp_dir]
    assert (tmp_dir / GROUPS_FILE).exists() and "does_not_know 2" in capsys.readouterr().out
