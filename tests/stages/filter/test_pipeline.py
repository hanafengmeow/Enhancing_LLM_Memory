"""The entry points of the filter scripts (elm.stages.filter.pipeline and scripts/filter/run_local.py), without
a GPU or the network: the measure path is the default, the old path runs only with --old-path, each path
refuses the other's options and every experiment key it does not read; and the refactor guard: the real
Qwen3-32B run's summaries are rebuilt byte for byte (in a temporary folder; the run itself is never written)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from elm.authorship.papers import load_candidate_papers
from elm.common import config, runs
from elm.common.config import ConfigError, prepared_dir, runs_dir
from elm.stages.filter import pipeline
from elm.stages.filter.pipeline import OLD_REBUILT_FILES, rebuild_check
from elm.stages.filter.results import BINS_FILE, GROUPS_FILE, MC_FILE

ROOT = Path(__file__).resolve().parents[3]
REAL_RUN = runs_dir("filter") / "2026-10-05_qwen3-32b_full"
OLD_EXP, MEASURE_EXP = "config/experiments/filter_cluster_full.yaml", "config/experiments/filter_v3_measure.yaml"

pytestmark = pytest.mark.skipif(not (prepared_dir() / "papers_9108.csv").exists(),
                                reason="data/prepared is empty: run scripts/prepare/build_questions.py first")


class AlwaysA:
    name = "fake-always-a"

    def mc(self, q):
        return {"probs": None, "chosen": "A", "answer_text": "A"}

    def open(self, title, year):
        return ""


@pytest.fixture()
def loads(tiny_model, tokenizer, monkeypatch):
    """The model loads of the entry points, recorded; the tiny random model is loaded instead of the real one."""
    import elm.llm.loading
    loaded = []
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: loaded.append(hf_id) or (tiny_model, tokenizer))
    return loaded


def run_script(name: str, monkeypatch, *argv):
    """scripts/filter/<name>.py run with ``argv`` (its main(), as from the command line)."""
    spec = importlib.util.spec_from_file_location(f"filter_{name}", ROOT / "scripts" / "filter" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", [f"{name}.py", *argv])
    module.main()


def write_experiment(folder: Path, name: str, **sections) -> str:
    """A filter experiment file ``folder/<name>.yaml`` (stage filter, backend local unless given)."""
    path = folder / f"{name}.yaml"
    path.write_text(yaml.safe_dump({"stage": "filter", "backend": "local", **sections}), encoding="utf-8")
    return str(path)


def test_the_old_path_runs_with_old_path_and_a_models_yaml_name(loads, tmp_dir):
    out = pipeline.run_local(model="qwen3-0.6b", limit=2, run_dir=str(tmp_dir), old_path=True, modes=["random_field"],
                             n_shuffles=2, experiment=OLD_EXP)
    assert loads == ["Qwen/Qwen3-0.6B"]
    card = runs.read_run_card(out)
    assert card["model"] == "Qwen/Qwen3-0.6B" and card["status"] == "complete" and card["settings"]["n_shuffles"] == 2
    assert "mode" not in card["settings"]                                    # an old-path run
    assert card["experiment"]["file"] == OLD_EXP and len(card["experiment"]["sha256"]) == 64
    assert (out / GROUPS_FILE).exists()
    assert len([json.loads(x) for x in (out / MC_FILE).read_text().splitlines()]) == 2 * 2


def test_the_measure_path_is_the_default(loads, tmp_dir, serve_team_items):
    """No --old-path and no kinds: the measure path with the team kind (before 2026-10-14 this ran the old path)."""
    serve_team_items(load_candidate_papers(2))
    out = pipeline.run_local(model="qwen3-0.6b", limit=2, run_dir=str(tmp_dir), batch_size=2, mc_batch_size=4)
    card = runs.read_run_card(out)
    assert card["settings"]["mode"] == "measure" and card["settings"]["kinds"] == ["team"] and card["status"] == "complete"
    assert not (out / GROUPS_FILE).exists() and (out / BINS_FILE).exists()
    with pytest.raises(ConfigError, match="no multiple-choice kind named"):
        pipeline.run_local(model="qwen3-0.6b", limit=2, run_dir=str(tmp_dir / "b"), kinds=[])   # empty is not "team"


def test_each_path_refuses_the_options_of_the_other_before_loading(loads, tmp_dir):
    with pytest.raises(ConfigError, match="mc_modes, n_shuffles: options of the old path.*add --old-path"):
        pipeline.run_local(model="qwen3-0.6b", limit=2, run_dir=str(tmp_dir), modes=["random_field"], n_shuffles=2)
    with pytest.raises(ConfigError, match="kinds, orders: options of the measure path.*leave out --old-path"):
        pipeline.run_local(model="qwen3-0.6b", limit=2, run_dir=str(tmp_dir), old_path=True, kinds=["team"], n_orders=4)
    for option in ("batch_size", "mc_batch_size", "noise_rerun", "noise_batch_size"):
        with pytest.raises(ConfigError, match=f"{option}: options of the measure path"):
            pipeline.run_local(model="qwen3-0.6b", limit=2, run_dir=str(tmp_dir), old_path=True, **{option: 1})
    assert loads == [] and not list(tmp_dir.iterdir())                      # nothing loaded, nothing written


def test_the_script_runs_an_old_path_experiment_only_with_old_path(loads, monkeypatch):
    """The experiment of the old path (grid.mc_modes) without --old-path is refused, never run as the measure path."""
    with pytest.raises(SystemExit, match="options of the old path.*add --old-path"):
        run_script("run_local", monkeypatch, "--exp", OLD_EXP, "--limit", "2")
    assert loads == []
    asked = []
    monkeypatch.setattr(pipeline, "run_local", lambda **kw: asked.append(kw))
    run_script("run_local", monkeypatch, "--exp", OLD_EXP, "--limit", "2", "--old-path")
    run_script("run_local", monkeypatch, "--exp", MEASURE_EXP, "--limit", "5", "--tag", "smoke-measure")
    old, measure = asked
    assert old["old_path"] and old["modes"] == ["random_field", "same_field_swap", "no_title", "collaborator_swap"]
    assert old["n_shuffles"] == 2 and old["kinds"] is None and old["limit"] == 2 and old["experiment"] == OLD_EXP
    assert not measure["old_path"] and measure["kinds"] == ["team", "team_b", "coauthor"] and measure["n_orders"] == 4
    assert (measure["noise_rerun"], measure["noise_batch_size"], measure["mc_batch_size"]) == (400, 1, 32)
    assert (measure["tag"], measure["limit"], measure["modes"], measure["n_shuffles"]) == ("smoke-measure", 5, None, None)


def test_an_experiment_key_the_path_does_not_read_is_refused_before_anything_is_loaded(loads, tmp_dir, monkeypatch):
    """A misspelt key, or one of the other path or of another stage, used to be ignored (the option kept its
    default, unnoticed): it is refused before the model is loaded or any network call (audit CFG-C1)."""
    from elm.llm import openrouter
    monkeypatch.setattr(openrouter, "list_models", lambda: pytest.fail("a network call before the keys were checked"))
    cases = [({"grid": {"kinds": ["team"], "mc_batch_sise": 16}}, {}, r"grid of .*unknown keys \['mc_batch_sise'\]"),
             ({"papers": {"limt": 5}}, {}, r"papers of .*unknown keys \['limt'\]"),
             ({"filter_run": "filter/x"}, {}, r"filter stage\): unknown keys \['filter_run'\]"),
             ({"grid": {"kinds": ["team"], "mc_modes": ["no_title"]}}, {}, r"unknown keys \['mc_modes'\]"),
             ({"grid": {"mc_modes": ["no_title"], "n_shuffle": 2}}, {"old_path": True}, r"unknown keys \['n_shuffle'\]")]
    for i, (sections, kw, msg) in enumerate(cases):
        with pytest.raises(ConfigError, match=msg):
            pipeline.run_local(model="qwen3-0.6b", limit=2, run_dir=str(tmp_dir / "run"),
                               experiment=write_experiment(tmp_dir, f"e{i}", **sections), **kw)
    exp = write_experiment(tmp_dir, "openrouter", backend="openrouter", grid={"worker": 4})
    with pytest.raises(ConfigError, match=r"grid of .*unknown keys \['worker'\]"):
        pipeline.run_openrouter(["qwen3-32b"], experiment=exp)
    assert loads == [] and not (tmp_dir / "run").exists()


def test_every_key_the_check_allows_is_read_by_the_scripts(tmp_dir, monkeypatch):
    """The other half of the key check: each allowed key reaches the pipeline through the scripts' mapping, so
    no allowed key is a silent no-op either."""
    from elm.stages.filter.measure.run import OPTION_KEYS
    asked = []
    monkeypatch.setattr(pipeline, "run_local", lambda **kw: asked.append(kw))
    monkeypatch.setattr(pipeline, "run_openrouter", lambda models, **kw: asked.append({"models": models, **kw}))
    grid = {"kinds": ["team", "coauthor"], "orders": 3, **{k: 10 + i for i, k in enumerate(OPTION_KEYS)}}
    exp = write_experiment(tmp_dir, "measure", grid=grid, papers={"limit": 7}, tag="t", model="qwen3-0.6b", description="d")
    pipeline.check_experiment(exp, ("kinds", "orders", *OPTION_KEYS))                  # every key is allowed ...
    run_script("run_local", monkeypatch, "--exp", exp)
    assert {k: asked[0]["n_orders" if k == "orders" else k] for k in grid} == grid     # ... and read
    assert (asked[0]["limit"], asked[0]["tag"], asked[0]["model"], asked[0]["old_path"]) == (7, "t", "qwen3-0.6b", False)
    old = write_experiment(tmp_dir, "old", grid={"mc_modes": ["no_title"], "n_shuffles": 3})
    pipeline.check_experiment(old, pipeline.OLD_GRID_KEYS)
    run_script("run_local", monkeypatch, "--exp", old, "--old-path")
    assert (asked[1]["modes"], asked[1]["n_shuffles"], asked[1]["old_path"]) == (["no_title"], 3, True)
    hosted = write_experiment(tmp_dir, "hosted", backend="openrouter", model="qwen3-32b",
                              grid={"mc_modes": ["no_title"], "n_shuffles": 3, "workers": 2})
    pipeline.check_experiment(hosted, pipeline.OPENROUTER_GRID_KEYS)
    run_script("run_openrouter", monkeypatch, "--exp", hosted)
    assert (asked[2]["models"], asked[2]["modes"], asked[2]["n_shuffles"], asked[2]["workers"]) == (["qwen3-32b"], ["no_title"], 3, 2)


def test_run_openrouter_refuses_models_without_an_openrouter_id():
    with pytest.raises(ConfigError, match="no openrouter_id"):
        pipeline.run_openrouter(["qwen3-0.6b"])                  # stops before any network call
    with pytest.raises(ConfigError, match="unknown model"):
        pipeline.run_openrouter(["qwen/qwen3-32b"])              # an OpenRouter id is not a model name
    with pytest.raises(ConfigError, match="at least one model"):
        pipeline.run_openrouter([])


def test_compare_models_compares_the_old_path_runs(tmp_dir, monkeypatch, capsys):
    monkeypatch.setattr(config, "runs_dir", lambda stage: tmp_dir / "runs" / stage)   # no run at all
    assert pipeline.compare_models().empty and "no filter runs found" in capsys.readouterr().out


def test_summarize_one_run(tmp_dir, capsys):
    from elm.stages.filter.old.runner import run_filter

    run_filter(AlwaysA(), tmp_dir, limit=2, modes=["random_field"])
    assert pipeline.summarize(str(tmp_dir)) == [tmp_dir]
    assert (tmp_dir / GROUPS_FILE).exists() and "does_not_know 2" in capsys.readouterr().out


def test_rebuild_check_rebuilds_every_file_without_touching_the_run(tmp_dir, capsys):
    from elm.stages.filter.old.runner import run_filter

    run_filter(AlwaysA(), tmp_dir, limit=2, modes=["random_field"])
    pipeline.summarize(str(tmp_dir))
    before = {n: (tmp_dir / n).stat().st_mtime_ns for n in OLD_REBUILT_FILES}
    assert rebuild_check(tmp_dir) == {name: True for name in OLD_REBUILT_FILES}
    assert pipeline.summarize(str(tmp_dir), compare_rebuild=True) == [tmp_dir]
    assert "summaries byte-identical" in capsys.readouterr().out
    assert {n: (tmp_dir / n).stat().st_mtime_ns for n in OLD_REBUILT_FILES} == before   # the run was not touched
    (tmp_dir / BINS_FILE).write_text("edited by hand\n", encoding="utf-8")
    assert rebuild_check(tmp_dir)[BINS_FILE] is False and rebuild_check(tmp_dir)[GROUPS_FILE]


def test_summarize_never_rewrites_a_finished_run(tmp_dir, monkeypatch, capsys):
    from elm.stages.filter.old.runner import run_filter

    monkeypatch.setattr(runs, "path", lambda key: tmp_dir)                 # tmp_dir/runs/ plays data/runs/
    run = tmp_dir / "runs" / "filter" / "2026-10-14_fake-always-a_smoke2"
    run.mkdir(parents=True)
    run_filter(AlwaysA(), run, limit=2, modes=["random_field"])
    pipeline.summarize(str(run))                                            # finishes it: status complete
    with pytest.raises(runs.FinishedRunError, match="rebuild-check"):
        pipeline.summarize(str(run))                                        # --run-dir on a finished run
    assert pipeline.summarize(str(run), compare_rebuild=True) == [run]      # the check still works on it
    assert "not touched" in capsys.readouterr().out


@pytest.mark.real_data
@pytest.mark.skipif(not (REAL_RUN / MC_FILE).exists(), reason="the Qwen3-32B filter run is not on this machine")
def test_rebuild_of_the_real_run_summary_is_byte_identical():
    before = {n: (REAL_RUN / n).stat().st_mtime_ns for n in OLD_REBUILT_FILES}
    same = rebuild_check(REAL_RUN)                       # the run folder itself is never written
    assert same[GROUPS_FILE] and same[BINS_FILE], same   # README.md may differ (it names the old scripts; HANDOFF)
    assert {n: (REAL_RUN / n).stat().st_mtime_ns for n in OLD_REBUILT_FILES} == before
