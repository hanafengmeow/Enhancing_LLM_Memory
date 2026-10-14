"""Run folders, run cards, the finished-run guard and the index (elm.common.runs)."""

import tempfile
from pathlib import Path

import pytest

from elm.common import runs


@pytest.fixture()
def tmp():
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix=".tmp_runs_") as d:
        yield Path(d)


def test_run_id_and_model_slug():
    assert runs.model_slug("qwen/qwen3-32b") == "qwen3-32b"
    assert runs.model_slug("Qwen/Qwen3-8B") == "qwen3-8b"
    assert runs.run_id("qwen/qwen3-32b", "full", "2026-10-05") == "2026-10-05_qwen3-32b_full"
    assert runs.run_id("Qwen/Qwen3-8B", "smoke20", "2026-10-05") == "2026-10-05_qwen3-8b_smoke20"


def test_default_tag():
    assert runs.default_tag(None) == "full" and runs.default_tag(5) == "smoke5"


def test_slug():
    assert runs.slug("qwen/qwen3-8b") == "qwen__qwen3-8b"
    assert runs.slug("Qwen/Qwen3-8B") == "Qwen__Qwen3-8B"


def test_new_run_dir_is_the_same_folder_for_the_same_name(tmp, monkeypatch):
    monkeypatch.setattr(runs, "runs_dir", lambda stage: tmp / "runs" / stage)
    a = runs.new_run_dir("filter", "qwen/qwen3-32b", "full", "2026-10-05")
    b = runs.new_run_dir("filter", "qwen/qwen3-32b", "full", "2026-10-05")
    c = runs.new_run_dir("filter", "qwen/qwen3-32b", "other", "2026-10-05")
    assert a == b and a.is_dir() and a.name == "2026-10-05_qwen3-32b_full" and c != a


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


def test_index_is_rebuilt_from_every_run_card(tmp, monkeypatch):
    monkeypatch.setattr(runs, "path", lambda key: tmp)
    r1 = tmp / "runs" / "filter" / "2026-10-05_m_full"
    r2 = tmp / "runs" / "filter" / "2026-10-04_m_smoke5"
    r3 = tmp / "runs" / "vectors" / "caa" / "2026-10-06_m_full"
    for r in (r1, r2, r3):
        r.mkdir(parents=True)
    runs.write_run_card(r1, date="2026-10-05", model="m", n_papers=10, one_line_result="first")
    runs.write_run_card(r2, date="2026-10-04", model="m", n_papers=5, one_line_result="a | b")
    runs.write_run_card(r3, date="2026-10-06", model="m")               # not summarised yet
    runs.write_run_card(r1, one_line_result="second")                  # every card write rebuilds the index
    index = tmp / runs.INDEX_FILE
    rows = [ln for ln in index.read_text(encoding="utf-8").splitlines() if ln.startswith("| 20")]
    assert len(rows) == 3 and rows[0].startswith("| 2026-10-04 | filter") and "second" in rows[1] and "first" not in rows[1]
    assert "[2026-10-05_m_full](runs/filter/2026-10-05_m_full/)" in rows[1]
    assert "| vectors | [2026-10-06_m_full](runs/vectors/caa/2026-10-06_m_full/)" in rows[2]
    assert "(not summarised yet)" in rows[2] and "a / b" in rows[0]   # a "|" would break the table
    (tmp / runs.INDEX_FILE).write_text("edited by hand", encoding="utf-8")
    assert runs.rebuild_index().read_text(encoding="utf-8").count("| 20") == 3     # rebuilt in full, never appended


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
    with pytest.raises(runs.FinishedRunError, match="rebuild-check"):
        runs.check_settings(run, {"a": 1})                             # every stage checks this before writing
    assert "n_papers" not in runs.read_run_card(run)                   # untouched
    copy = tmp / "copy_outside_data_runs"                              # a test folder or a rebuild check: not a run
    copy.mkdir()
    shutil.copy(run / runs.RUN_CARD, copy / runs.RUN_CARD)
    assert runs.write_run_card(copy, n_papers=1)["n_papers"] == 1


def test_cards_outside_data_runs_leave_the_index_alone(tmp, monkeypatch):
    monkeypatch.setattr(runs, "path", lambda key: tmp / "data")
    runs.write_run_card(tmp, model="m")                                # a test folder, not under data/runs/
    assert not (tmp / "data" / runs.INDEX_FILE).exists()


def test_run_card_records_the_environment(tmp):
    card = runs.write_run_card(tmp, model="m")
    assert card["transformers_version"] and card["torch_version"]       # both installed in .venv
    assert card["gpu"] == "cpu" or isinstance(card["gpu"], str)


def test_check_upstream(tmp, monkeypatch, capsys):
    monkeypatch.setattr(runs, "path", lambda key: tmp)
    run = tmp / "runs" / "filter" / "2026-10-05_qwen3-32b_full"
    run.mkdir(parents=True)
    with pytest.raises(runs.UpstreamError, match="does not exist"):
        runs.check_upstream("filter/2026-10-05_qwen3-32b_full", "qwen3-32b")     # no run.json yet
    (run / runs.RUN_CARD).write_text('{"model": "qwen/qwen3-32b", "status": "partial", "backend": "openrouter"}')
    with pytest.raises(runs.UpstreamError, match="not complete"):
        runs.check_upstream("filter/2026-10-05_qwen3-32b_full", "qwen3-32b")
    (run / runs.RUN_CARD).write_text('{"model": "qwen/qwen3-32b", "status": "complete", "backend": "openrouter"}')
    assert runs.check_upstream("filter/2026-10-05_qwen3-32b_full", "qwen3-32b") == run
    assert "comes from OpenRouter" in capsys.readouterr().out
    with pytest.raises(runs.UpstreamError, match="made with"):
        runs.check_upstream("filter/2026-10-05_qwen3-32b_full", "qwen3-8b")
    assert runs.check_upstream("filter/2026-10-05_qwen3-32b_full", "qwen3-0.6b", smoke=True) == run
    assert "smoke test: continuing" in capsys.readouterr().out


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



def test_check_upstream_refuses_a_run_whose_big_files_did_not_come_with_it(tmp, monkeypatch):
    monkeypatch.setattr(runs, "path", lambda key: tmp)
    run = tmp / "runs" / "gap" / "2026-10-16_m_cand"
    run.mkdir(parents=True)
    runs.write_run_card(run, model="Qwen/Qwen3-32B", status="complete")
    runs.write_not_in_git(run, [("candidate_logp.jsonl", 160_000_000)])
    runs.write_not_in_git(run, [("extra.jsonl", 120_000_000)])          # entries are merged, not replaced
    assert runs.files_not_in_git(run) == {"candidate_logp.jsonl": "160000000", "extra.jsonl": "120000000"}
    with pytest.raises(runs.UpstreamError, match="not in git.*candidate_logp.jsonl"):
        runs.check_upstream(run, "qwen3-32b")                            # the laptop after git pull
    for name in ("candidate_logp.jsonl", "extra.jsonl"):
        (run / name).write_text("{}\n", encoding="utf-8")                # copied from the cluster
    assert runs.check_upstream(run, "qwen3-32b") == run
    assert not list(run.glob(".*.tmp")) and not list(tmp.glob(".*.tmp"))   # atomic writes leave nothing behind
