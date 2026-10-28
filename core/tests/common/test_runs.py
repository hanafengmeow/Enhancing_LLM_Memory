"""Run folders, run cards, the finished-run guard and the claim check (shared_core.common.runs); the code-commit check:
test_runs_code_commit.py."""

import json
import os
import subprocess

import pytest

from shared_core.common import claims, config, runs  # noqa: E402
from shared_core.common.config import registered_experiments   # the real registry (the conftest adds the test folder)

EXP = "core_test_experiment"          # the experiment the core's conftest names and registers


def test_run_id_and_model_slug():
    assert runs.model_slug("qwen/qwen3-32b") == "qwen3-32b"
    assert runs.model_slug("Qwen/Qwen3-8B") == "qwen3-8b"
    assert runs.run_id("qwen/qwen3-32b", "full", "2026-10-05") == "2026-10-05_qwen3-32b_full"
    assert runs.run_id("Qwen/Qwen3-8B", "smoke20", "2026-10-05") == "2026-10-05_qwen3-8b_smoke20"


def test_default_tag():
    from shared_core.common.config import ConfigError
    assert runs.default_tag(None) == "full" and runs.default_tag(5) == "smoke5"
    for bad in (0, -1):                                                 # 0 never means "every paper"
        with pytest.raises(ConfigError, match="at least 1"):
            runs.default_tag(bad)


def test_new_run_dir_is_the_same_folder_for_the_same_name(tmp, monkeypatch):
    monkeypatch.setattr(runs, "runs_dir", lambda stage: tmp / "runs" / stage)
    a = runs.new_run_dir("filter", "qwen/qwen3-32b", "full", "2026-10-05")
    b = runs.new_run_dir("filter", "qwen/qwen3-32b", "full", "2026-10-05")
    c = runs.new_run_dir("filter", "qwen/qwen3-32b", "other", "2026-10-05")
    assert a == b and a.is_dir() and a.name == "2026-10-05_qwen3-32b_full" and c != a


def test_a_run_without_run_dir_lands_in_the_tests_data_root(core_data_root):
    """core/tests/conftest.py: a run made without ``run_dir`` lands under the session's throwaway data root
    ($CORE_DATA_ROOT = core/tests/.tmp_data_*/core_test_experiment), never under an experiment's real data/runs/."""
    run = runs.new_run_dir("steer", "qwen3-0.6b", "fixture-check", "2026-10-15")
    assert run == core_data_root / "data" / "runs" / "steer" / "2026-10-15_qwen3-0.6b_fixture-check" and runs.is_real_run(run)
    assert not (config.REPO / EXP).exists()


def test_without_a_job_s_data_root_the_runs_are_the_experiment_folder_s(monkeypatch):
    monkeypatch.delenv(config.DATA_ROOT_ENV)
    assert runs.runs_root() == config.REPO / EXP / "data" / "runs"


@pytest.mark.real_data
@pytest.mark.parametrize("name", sorted(registered_experiments()))
def test_the_real_data_runs_holds_no_empty_folder(name):
    """Each experiment's real <name>/data/runs/ holds runs only: an empty folder there is a test artefact (2026-10-15:
    three empty steer folders left by refusal tests run against the real data root), never a result."""
    root = config.REPO / name / "data" / "runs"
    empty = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_dir() and not any(p.iterdir()))
    assert empty == []


def test_vector_runs_have_a_method_level_and_comparisons_are_runs_of_their_stage(tmp, monkeypatch):
    monkeypatch.setattr(runs, "runs_dir", lambda stage: tmp / "runs" / stage)
    v = runs.new_run_dir("vectors", "Qwen/Qwen3-32B", "full", "2026-10-12", method="caa")
    assert v == tmp / "runs" / "vectors" / "caa" / "2026-10-12_qwen3-32b_full" and v.is_dir()
    assert runs.compare_run_id("models", "2026-10-12") == "2026-10-12_compare-models"
    c = runs.new_compare_dir("filter", "models", "2026-10-12")
    assert c == tmp / "runs" / "filter" / "2026-10-12_compare-models" and c.is_dir()


def test_run_ref_and_resolve_run(tmp, monkeypatch):
    monkeypatch.setattr(runs, "path", lambda key: tmp)
    run = tmp / "runs" / "filter" / "2026-10-05_m_full"
    run.mkdir(parents=True)
    assert runs.run_ref(run) == "filter/2026-10-05_m_full"
    assert runs.resolve_run("filter/2026-10-05_m_full") == run           # a run id
    assert runs.resolve_run(run) == run                                  # a folder
    assert runs.resolve_run("filter/not_there") == tmp / "runs" / "filter" / "not_there"


def test_a_job_writes_its_runs_into_the_data_root_without_an_index_and_names_files_from_it(tmp, monkeypatch):
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(tmp / EXP))            # job.sh: <the main clone>/<experiment>
    data = (tmp / EXP).resolve() / "data"
    run = runs.new_run_dir("filter", "m", "dataroot", "2026-10-16")
    assert run == data / "runs" / "filter" / "2026-10-16_m_dataroot" and runs.is_real_run(run)
    assert runs.run_ref(run) == "filter/2026-10-16_m_dataroot"
    assert runs.resolve_run("filter/2026-10-16_m_dataroot") == run
    assert runs.resolve_run("data/runs/filter/2026-10-16_m_dataroot") == run   # a path relative to the clone
    runs.write_run_card(run, model="m", settings={})
    assert not (data / "INDEX.md").exists()                             # an experiment keeps no index (CAA's only)
    assert (data / "cache" / "claims" / "filter" / ("2026-10-16_m_dataroot" + claims.SUFFIX)).is_file()
    copied = data / "inputs" / "papers.csv"
    copied.parent.mkdir(parents=True)
    copied.write_text("a\n", encoding="utf-8")
    assert runs.file_entry(copied)["file"] == f"{EXP}/data/inputs/papers.csv"             # data: from the clone
    assert runs.file_entry(config.CONFIG_DIR / "base.yaml")["file"] == "core/config/base.yaml"   # code: from REPO
    assert runs.file_entry(config.ROOT / "data" / "inputs" / "papers_9108.csv")["file"] == "core/data/inputs/papers_9108.csv"


def test_an_experiment_file_is_recorded_by_its_repository_path(tmp, monkeypatch):
    """The form provenance.changes_outputs compares a changed file with (review of 2026-10-28, C1)."""
    monkeypatch.setattr(runs, "REPO", tmp.resolve())
    rel = f"{EXP}/config/experiments/select_small.yaml"
    (tmp / rel).parent.mkdir(parents=True)
    (tmp / rel).write_text("seed: 42\n", encoding="utf-8")
    assert runs.experiment_entry(rel)["experiment"]["file"] == rel
    assert runs.experiment_entry(tmp / rel)["experiment"]["file"] == rel
    assert runs.experiment_entry(None) == {}


def test_today_honours_the_run_date_of_a_chained_job(monkeypatch):
    monkeypatch.setenv(runs.RUN_DATE_ENV, "2026-10-01")
    assert runs.today() == "2026-10-01" and runs.run_id("m", "full") == "2026-10-01_m_full"
    monkeypatch.delenv(runs.RUN_DATE_ENV)
    import datetime
    assert runs.today() == datetime.date.today().isoformat()


def test_run_card_is_updated_not_replaced(tmp):
    runs.write_run_card(tmp, model="m", settings={"a": 1})
    card = runs.write_run_card(tmp, n_papers=3)
    assert card["model"] == "m" and card["n_papers"] == 3 and card["run_id"] == tmp.name
    assert card["upstream_runs"] == [] and "git_commit" in card and "code_warning" in card
    assert card["created"] <= card["updated"]


def test_check_settings(tmp):
    runs.check_settings(tmp, {"a": 1})                       # empty folder: fine
    runs.write_run_card(tmp, settings={"a": 1, "b": {"c": 2}})
    runs.check_settings(tmp, {"a": 1, "b": {"c": 2}})        # same settings: fine
    with pytest.raises(runs.RunConfigError, match="new --tag") as e:
        runs.check_settings(tmp, {"a": 1, "b": {"c": 3}})
    assert "b:" in str(e.value)


def test_a_finished_run_under_data_runs_is_never_rewritten(tmp, monkeypatch):
    import shutil
    monkeypatch.setattr(runs, "path", lambda key: tmp)
    run = tmp / "runs" / "filter" / "2026-10-05_m_full"
    run.mkdir(parents=True)
    runs.write_run_card(run, model="m", settings={"a": 1}, status="started")
    runs.check_settings(run, {"a": 1})                                 # in progress: may be continued
    assert not runs.is_finished(run)
    runs.write_run_card(run, status="partial")                         # ... and refreshed
    card = runs.write_run_card(run, status="complete")                 # the write that finishes it is fine
    assert runs.is_finished(run) and card["status"] == "complete"
    with pytest.raises(runs.FinishedRunError, match="never rewritten"):
        runs.write_run_card(run, n_papers=1)
    with pytest.raises(runs.FinishedRunError, match="its stage's rebuild check") as e:
        runs.check_settings(run, {"a": 1})                             # every stage checks this before writing
    assert "rebuild-check" in str(e.value)
    assert "n_papers" not in runs.read_run_card(run)                   # untouched
    copy = tmp / "copy_outside_data_runs"                              # a test folder or a rebuild check: not a run
    copy.mkdir()
    shutil.copy(run / runs.RUN_CARD, copy / runs.RUN_CARD)
    assert runs.write_run_card(copy, n_papers=1)["n_papers"] == 1


def test_run_card_records_the_environment(tmp):
    card = runs.write_run_card(tmp, model="m")
    assert card["transformers_version"] and card["torch_version"]       # both installed in .venv
    assert card["gpu"] == "cpu" or isinstance(card["gpu"], str)


def test_a_cluster_job_lists_each_run_it_writes_once(tmp, monkeypatch):
    monkeypatch.setattr(runs, "path", lambda key: tmp)
    listing = tmp / "logs" / "runs_42.txt"
    monkeypatch.setenv(runs.JOB_RUNS_ENV, str(listing))
    run = tmp / "runs" / "vectors" / "caa" / "2026-10-16_m_c1"
    run.mkdir(parents=True)
    runs.write_run_card(run, model="m", status="started")
    runs.write_run_card(run, status="complete")
    (tmp / "not_a_run").mkdir()
    runs.write_run_card(tmp / "not_a_run", model="m")                 # a folder outside data/runs/: not listed
    assert listing.read_text(encoding="utf-8") == "vectors/caa/2026-10-16_m_c1\n"
    monkeypatch.delenv(runs.JOB_RUNS_ENV)
    other = tmp / "runs" / "filter" / "2026-10-16_m_full"
    other.mkdir(parents=True)
    runs.write_run_card(other, model="m")                              # the laptop: no listing
    assert listing.read_text(encoding="utf-8") == "vectors/caa/2026-10-16_m_c1\n"


def test_check_settings_can_leave_keys_out(tmp):
    runs.write_run_card(tmp, settings={"a": 1, "batch_size": 8})
    with pytest.raises(runs.RunConfigError, match="batch_size"):
        runs.check_settings(tmp, {"a": 1, "batch_size": 4})
    runs.check_settings(tmp, {"a": 1, "batch_size": 4}, ignore=("batch_size",))
    assert runs.settings_diff({"a": 1, "b": 2}, {"a": 1, "c": 3}, ignore=("c",)) == {"b": (2, None)}


def test_check_settings_reads_the_stored_settings_with_todays_names(tmp):
    """``recorded_as``: the stage's reading of a stored setting renamed since (the group names of 2026-10-18): the
    run is compared on what it means; run.json is not changed; a real difference is still refused."""
    runs.write_run_card(tmp, settings={"groups": ["target"], "n": 1})
    rename = lambda s: {**s, "groups": ["known" if g == "target" else g for g in s["groups"]]}   # noqa: E731
    with pytest.raises(runs.RunConfigError, match="groups"):
        runs.check_settings(tmp, {"groups": ["known"], "n": 1})
    runs.check_settings(tmp, {"groups": ["known"], "n": 1}, recorded_as=rename)
    assert runs.read_run_card(tmp)["settings"]["groups"] == ["target"]
    with pytest.raises(runs.RunConfigError, match="'n'|n:"):
        runs.check_settings(tmp, {"groups": ["known"], "n": 2}, recorded_as=rename)


def test_run_card_keeps_one_segment_per_change_of_provenance(tmp, monkeypatch):
    runs.write_run_card(tmp, model="m", status="started")
    card = runs.write_run_card(tmp, n_papers=3)                         # same process: still one segment
    assert len(card["segments"]) == 1
    seg = card["segments"][0]
    assert set(seg) >= {"git_commit", "torch_version", "transformers_version", "gpu", "time"}
    assert seg["git_commit"] == card["git_commit"] and seg["gpu"] == card["gpu"]
    real = runs.environment_info
    monkeypatch.setattr(runs, "environment_info", lambda: {**real(), "gpu": "NVIDIA H200"})
    card = runs.write_run_card(tmp, status="partial")                   # the next segment ran on a GPU
    assert [s["gpu"] for s in card["segments"]] == [seg["gpu"], "NVIDIA H200"] and card["gpu"] == "NVIDIA H200"
    assert len(runs.write_run_card(tmp, status="partial")["segments"]) == 2
    # a card written before segments existed starts with its own provenance
    old = {"run_id": "x", "git_commit": "a" * 40, "torch_version": "2.0", "transformers_version": "4.0", "gpu": "A100",
           "updated": "2026-10-01T00:00:00"}
    (tmp / runs.RUN_CARD).write_text(json.dumps(old), encoding="utf-8")
    segs = runs.write_run_card(tmp, status="partial")["segments"]
    assert segs[0] == {"git_commit": "a" * 40, "submitted_commit": None, "torch_version": "2.0",
                       "transformers_version": "4.0", "gpu": "A100", "time": "2026-10-01T00:00:00"}
    assert len(segs) == 2 and segs[1]["gpu"] == "NVIDIA H200"


def test_two_processes_never_write_one_run(tmp, monkeypatch):
    import socket
    monkeypatch.setattr(runs, "path", lambda key: tmp)
    for key in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"):
        monkeypatch.delenv(key, raising=False)
    run = tmp / "runs" / "filter" / "2026-10-16_m_full"
    run.mkdir(parents=True)
    runs.check_settings(run, {"a": 1})                                  # a new run: this process claims it
    claim = tmp / "cache" / "claims" / "filter" / ("2026-10-16_m_full" + claims.SUFFIX)
    assert claims.read(claim)["pid"] == os.getpid() and not list(run.iterdir())   # outside the run folder
    runs.write_run_card(run, settings={"a": 1}, status="started")       # the same process: fine
    claims.release(claim)
    claim.write_text(json.dumps({"host": socket.gethostname(), "pid": os.getppid(), "slurm_job_id": None}),
                     encoding="utf-8")                                  # the same command started a second time
    with pytest.raises(runs.RunClaimedError, match="being written by") as e:
        runs.check_settings(run, {"a": 1})
    assert isinstance(e.value, runs.RunConfigError)                      # scripts turn it into a short message
    with pytest.raises(runs.RunClaimedError):
        runs.write_run_card(run, status="partial")
    assert runs.read_run_card(run)["status"] == "started"               # nothing was written
    ignored = subprocess.run(["git", "-C", str(config.REPO), "check-ignore", "-q", "--no-index",
                              f"{EXP}/data/cache/claims/filter/2026-10-16_m_full.claim.json"])
    assert ignored.returncode == 0                                      # .gitignore keeps the claims out of git
