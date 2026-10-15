"""The gap stage's entry point (elm.stages.gap.pipeline) before the model is loaded: the experiment file's keys,
the filter run, the run folder's settings (a resume with other files, another limit or batch size is refused) and
a complete run (nothing to do) -- every one decided without loading a model."""

import json

import pytest

torch = pytest.importorskip("torch")

import elm.llm.loading  # noqa: E402
from elm.common import runs  # noqa: E402
from elm.common.config import ConfigError, model_spec, prepared_dir  # noqa: E402
from elm.stages.filter.results import OPEN_FILE  # noqa: E402
from elm.stages.gap import pipeline  # noqa: E402
from elm.stages.gap.candidates import batch_size_of, candidates_settings, input_hashes  # noqa: E402

pytestmark = pytest.mark.skipif(not (prepared_dir() / "candidates.jsonl").exists(), reason="data/prepared/candidates.jsonl is not built")
MODEL = "qwen3-0.6b"


@pytest.fixture()
def no_model(monkeypatch):
    """Any attempt to load a model fails the test."""
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the model must not be loaded"))


def filter_run(folder, model="Qwen/Qwen3-0.6B"):
    folder.mkdir(parents=True)
    (folder / OPEN_FILE).write_text(json.dumps({"paper_id": "p", "generated_text": "x", "own_first_name": "O. Own"}) + "\n",
                                    encoding="utf-8")
    (folder / "run.json").write_text(json.dumps({"run_id": folder.name, "model": model, "status": "complete",
                                                 "settings": {"mode": "measure"}}), encoding="utf-8")
    return folder


def card(run_dir, filter_dir, status, limit=2, **changed):
    """A run card as score_candidates writes it, with ``changed`` settings replaced."""
    settings = candidates_settings(model_spec(MODEL)["hf_id"], batch_size_of(None), limit, runs.run_ref(filter_dir), input_hashes())
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps({"run_id": run_dir.name, "status": status, "upstream_runs": [runs.run_ref(filter_dir)],
                                                  "settings": {**settings, "model_revision": None, "chat_template_sha256": "t",
                                                               **changed}}), encoding="utf-8")


def test_the_experiment_file_is_checked_before_anything_loads(tmp_dir, no_model):
    pipeline.check_experiment("config/experiments/gap_v3_candidates.yaml")              # the real file passes
    for text, unknown in (("grid: {batch_sise: 4}", "batch_sise"),                     # a typo never falls back to base.yaml
                          ("split: v1", "split"),                                       # a key of the old path: refused, not ignored
                          ("papers: {limit: 5, splits: [build]}", "splits")):
        bad = tmp_dir / "gap_bad.yaml"
        bad.write_text(f"stage: gap\nfilter_run: filter/x\n{text}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match=unknown):
            pipeline.run_gap(model=MODEL, experiment=str(bad), filter_run="filter/x")
    with pytest.raises(ConfigError, match="filter-run"):
        pipeline.run_gap(model=MODEL, run_dir=str(tmp_dir / "x"), filter_run=None)
    with pytest.raises(ConfigError, match="batch_size must be at least 1"):
        pipeline.run_gap(model=MODEL, run_dir=str(tmp_dir / "x"), filter_run=str(filter_run(tmp_dir / "f")), batch_size=0)


def test_a_continued_run_with_other_settings_or_files_is_refused_before_loading(tmp_dir, no_model):
    """A started run (a stopped job) continued with another --limit, or after candidates.jsonl was rebuilt (its
    recorded sha256 differs): refused, and the model never loaded."""
    f = filter_run(tmp_dir / "filter")
    run = tmp_dir / "gap"
    card(run, f, runs.STARTED, limit=1)
    with pytest.raises(runs.RunConfigError, match="limit"):
        pipeline.run_gap(model=MODEL, run_dir=str(run), filter_run=str(f), limit=2)
    card(run, f, runs.STARTED, candidates_sha256="0" * 64)
    with pytest.raises(runs.RunConfigError, match="candidates_sha256"):
        pipeline.run_gap(model=MODEL, run_dir=str(run), filter_run=str(f), limit=2)
    card(run, f, runs.STARTED, papers_sha256="0" * 64)
    with pytest.raises(runs.RunConfigError, match="papers_sha256"):
        pipeline.run_gap(model=MODEL, run_dir=str(run), filter_run=str(f), limit=2)


def test_a_complete_run_is_nothing_to_do_or_refused_never_loaded(tmp_dir, no_model, capsys):
    f = filter_run(tmp_dir / "filter")
    run = tmp_dir / "gap"
    card(run, f, runs.COMPLETE)                                                         # the same settings: a chain's next task
    assert pipeline.run_gap(model=MODEL, run_dir=str(run), filter_run=str(f), limit=2) == run
    assert "already complete: nothing to do" in capsys.readouterr().out
    with pytest.raises(runs.RunConfigError, match=r"complete run with other settings \(batch_size\)"):
        pipeline.run_gap(model=MODEL, run_dir=str(run), filter_run=str(f), limit=2, batch_size=batch_size_of(None) + 1)
