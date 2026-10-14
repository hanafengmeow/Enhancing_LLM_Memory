"""The entry points of the filter scripts (elm.stages.filter.pipeline), without a GPU or the network,
and the refactor guard: the real Qwen3-32B run's summaries are rebuilt byte for byte (in a temporary
folder; the run itself is never written)."""

import json

import pytest

from elm.common import runs
from elm.common.config import ConfigError, prepared_dir, runs_dir
from elm.stages.filter import pipeline
from elm.stages.filter.pipeline import REBUILT_FILES, rebuild_check
from elm.stages.filter.results import BINS_FILE, GROUPS_FILE, MC_FILE

REAL_RUN = runs_dir("filter") / "2026-10-05_qwen3-32b_full"

pytestmark = pytest.mark.skipif(not (prepared_dir() / "papers_9108.csv").exists(),
                                reason="data/prepared is empty: run scripts/prepare/build_questions.py first")


class AlwaysA:
    name = "fake-always-a"

    def mc(self, q):
        return {"probs": None, "chosen": "A", "answer_text": "A"}

    def open(self, title, year):
        return ""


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

    run_filter(AlwaysA(), tmp_dir, limit=2, modes=["random_field"])
    assert pipeline.summarize(str(tmp_dir)) == [tmp_dir]
    assert (tmp_dir / GROUPS_FILE).exists() and "does_not_know 2" in capsys.readouterr().out


def test_rebuild_check_rebuilds_every_file_without_touching_the_run(tmp_dir, capsys):
    from elm.stages.filter.runner import run_filter

    run_filter(AlwaysA(), tmp_dir, limit=2, modes=["random_field"])
    pipeline.summarize(str(tmp_dir))
    before = {n: (tmp_dir / n).stat().st_mtime_ns for n in REBUILT_FILES}
    assert rebuild_check(tmp_dir) == {name: True for name in REBUILT_FILES}
    assert pipeline.summarize(str(tmp_dir), compare_rebuild=True) == [tmp_dir]
    assert "summaries byte-identical" in capsys.readouterr().out
    assert {n: (tmp_dir / n).stat().st_mtime_ns for n in REBUILT_FILES} == before   # the run was not touched
    (tmp_dir / BINS_FILE).write_text("edited by hand\n", encoding="utf-8")
    assert rebuild_check(tmp_dir)[BINS_FILE] is False and rebuild_check(tmp_dir)[GROUPS_FILE]


def test_summarize_never_rewrites_a_finished_run(tmp_dir, monkeypatch, capsys):
    from elm.stages.filter.runner import run_filter

    monkeypatch.setattr(runs, "path", lambda key: tmp_dir)                 # tmp_dir/runs/ plays data/runs/
    run = tmp_dir / "runs" / "filter" / "2026-10-14_fake-always-a_smoke2"
    run.mkdir(parents=True)
    run_filter(AlwaysA(), run, limit=2, modes=["random_field"])
    pipeline.summarize(str(run))                                            # finishes it: status complete
    with pytest.raises(runs.FinishedRunError, match="rebuild-check"):
        pipeline.summarize(str(run))                                        # --run-dir on a finished run
    assert pipeline.summarize(str(run), compare_rebuild=True) == [run]      # the check still works on it
    assert "not touched" in capsys.readouterr().out


@pytest.mark.skipif(not (REAL_RUN / MC_FILE).exists(), reason="the Qwen3-32B filter run is not on this machine")
def test_rebuild_of_the_real_run_summary_is_byte_identical():
    before = {n: (REAL_RUN / n).stat().st_mtime_ns for n in REBUILT_FILES}
    same = rebuild_check(REAL_RUN)                       # the run folder itself is never written
    assert same[GROUPS_FILE] and same[BINS_FILE], same   # README.md may differ (it names the old scripts; HANDOFF)
    assert {n: (REAL_RUN / n).stat().st_mtime_ns for n in REBUILT_FILES} == before
