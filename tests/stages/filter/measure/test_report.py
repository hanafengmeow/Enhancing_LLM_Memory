"""The summary of a measure run (elm.stages.filter.measure.report): the per-bin table, the run card with
the status from the expected counts, the README, the byte-for-byte rebuild check of the pipeline, the
entry point of run_local.py and the loaders of results.py for a measure run."""

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from elm.authorship.papers import load_candidate_papers  # noqa: E402
from elm.common import runs  # noqa: E402
from elm.common.config import prepared_dir  # noqa: E402
from elm.stages.filter import pipeline  # noqa: E402
from elm.stages.filter.measure import run as measure  # noqa: E402
from elm.stages.filter.measure.report import summarize_measure  # noqa: E402
from elm.stages.filter.report import summarize_run  # noqa: E402
from elm.stages.filter.results import (  # noqa: E402
    BINS_FILE, MEASURE_BIN_COLUMNS, NOISE_FILE, is_measure_run, load_measure_mc, load_measure_open, load_noise_rows,
    load_own_first_names,
)

N = 3

pytestmark = pytest.mark.skipif(not (prepared_dir() / "papers_9108.csv").exists(),
                                reason="data/prepared is empty: run scripts/prepare/build_questions.py first")


@pytest.fixture()
def measured(tiny_model, tokenizer, tmp_dir, serve_team_items):
    """A measure run of N papers in tmp_dir, not yet summarised (items served instead of mc_team.jsonl)."""
    serve_team_items(load_candidate_papers(N))
    return measure.run_measure(tiny_model, tokenizer, "tiny/random", run_dir=tmp_dir, limit=N, batch_size=2,
                               mc_batch_size=4, noise_rerun=2, noise_batch_size=1, max_new_tokens=5)


def test_summary_table_card_and_readme(measured, capsys):
    assert is_measure_run(measured)
    df, table = summarize_run(measured)                                    # report.py hands a measure run over
    assert len(df) == N and tuple(pd.read_csv(measured / BINS_FILE).columns) == MEASURE_BIN_COLUMNS
    assert list(table.index)[-1] == "all" and table.loc["all", "n"] == N
    assert table.loc["all", "team_n"] == N and 0 <= table.loc["all", "team_acc"] <= 1
    assert 0 < table.loc["all", "team_mass_mean"] < 1 and table.loc["all", "noise_n"] == 2
    assert table.loc["all", "noise_changed_%"] == 0 and table.loc["all", "mean_n_names"] >= 0
    card = runs.read_run_card(measured)
    assert card["status"] == "complete" and card["n_papers"] == N and card["mc_kinds"] == ["team"] and card["n_orders"] == 4
    assert card["requests"] == {"ok": {"open": N, "mc": {"team": N * 4}, "noise": 2}, "expected": card["expected"]}
    assert len(card["result_sentences"]) == 3 and "batching noise" in card["result_sentences"][2]
    inputs = [e["file"].split("/")[-1] for e in card["inputs"]]
    assert inputs[0] == "papers_9108.csv" and set(inputs) <= {"papers_9108.csv", "mc_team.jsonl", "mc_team_b.jsonl"}   # the item files are listed when they exist on disk
    assert [e["file"].split("/")[-1] for e in card["prompts"]] == ["open_question.json", "mc_recognition.txt"]
    readme = (measured / "README.md").read_text(encoding="utf-8")
    for part in ("measure path", "## Result in 3 sentences", "### Columns of `mc_results.jsonl`", "| `own_first_name` |",
                 "| `mass` |", "### Kind `team`, order 0", "### Open question", "The model answered:"):
        assert part in readme
    assert "team" in capsys.readouterr().out
    # the loaders of results.py
    assert len(load_measure_open(measured)) == N and len(load_measure_mc(measured)) == N * 4
    assert load_measure_mc(measured, "coauthor") == [] and len(load_noise_rows(measured)) == 2
    own = load_own_first_names(measured)
    assert set(own) == {r["paper_id"] for r in load_measure_open(measured)}
    assert all(v is None or isinstance(v, str) for v in own.values())


def test_summary_with_the_second_draw_adds_its_four_columns(tiny_model, tokenizer, tmp_dir, serve_team_items):
    papers = load_candidate_papers(N)
    serve_team_items(papers, papers_b=papers[:1])
    out = measure.run_measure(tiny_model, tokenizer, "tiny/random", run_dir=tmp_dir, limit=N, batch_size=2, mc_batch_size=4,
                              noise_rerun=0, max_new_tokens=5, kinds=["team", "team_b"])
    df, table = summarize_measure(out, verbose=False)
    extra = ("team_b_n", "team_b_acc", "team_b_all_orders_%", "team_b_mass_mean")
    assert tuple(pd.read_csv(out / BINS_FILE).columns) == (*MEASURE_BIN_COLUMNS[:-2], *extra, *MEASURE_BIN_COLUMNS[-2:])
    assert table.loc["all", "team_n"] == N and table.loc["all", "team_b_n"] == 1 and 0 <= table.loc["all", "team_b_acc"] <= 1
    assert df["team_b_n_orders"].notna().sum() == 1 and df["team_b_n_orders"].max() == 4
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["mc_kinds"] == ["team", "team_b"]
    assert card["requests"]["ok"]["mc"] == {"team": N * 4, "team_b": 4}
    assert "team_b: all 4 orders right for" in card["one_line_result"]
    assert len(load_measure_mc(out, "team_b")) == 4
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "### Kind `team_b`, order 0" in readme and "`team_b`" in readme


def test_status_is_partial_until_every_expected_row_is_there(measured):
    (measured / NOISE_FILE).unlink()
    summarize_measure(measured, verbose=False)
    assert runs.read_run_card(measured)["status"] == "partial"


def test_rebuild_check_of_a_measure_run(measured, capsys):
    summarize_measure(measured, verbose=False)
    before = {n: (measured / n).stat().st_mtime_ns for n in pipeline.MEASURE_REBUILT_FILES}
    assert pipeline.rebuilt_files(measured) == pipeline.MEASURE_REBUILT_FILES
    assert pipeline.rebuild_check(measured) == {BINS_FILE: True, "README.md": True}
    assert pipeline.summarize(str(measured), compare_rebuild=True) == [measured]
    assert "summaries byte-identical" in capsys.readouterr().out
    assert {n: (measured / n).stat().st_mtime_ns for n in pipeline.MEASURE_REBUILT_FILES} == before
    (measured / BINS_FILE).write_text("edited\n", encoding="utf-8")
    assert pipeline.rebuild_check(measured)[BINS_FILE] is False


def test_run_local_measure_path(tiny_model, tokenizer, tmp_dir, monkeypatch, serve_team_items):
    import elm.llm.local
    monkeypatch.setattr(elm.llm.local, "load_model", lambda hf_id: (tiny_model, tokenizer))
    serve_team_items(load_candidate_papers(2))
    exp = "config/experiments/filter_v3_measure.yaml"
    out = pipeline.run_local(model="qwen3-0.6b", limit=2, run_dir=str(tmp_dir), kinds=["team"], batch_size=2,
                             mc_batch_size=4, noise_rerun=1, experiment=exp)
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["model"] == "Qwen/Qwen3-0.6B" and card["settings"]["mode"] == "measure"
    assert card["settings"]["decoding"]["max_new_tokens"] == 96 and card["experiment"]["file"] == exp
    assert (out / BINS_FILE).exists() and len(load_measure_mc(out)) == 2 * 4 and len(load_noise_rows(out)) == 1


def test_an_old_mode_run_has_no_own_first_names(tmp_dir):
    from elm.stages.filter.results import OPEN_FILE
    (tmp_dir / OPEN_FILE).write_text('{"paper_id": "a", "generated_text": "X; Y", "m": 0}\n', encoding="utf-8")
    assert not is_measure_run(tmp_dir)
    with pytest.raises(ValueError, match="own_first_name"):
        load_own_first_names(tmp_dir)
