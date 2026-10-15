"""Writing an old-path filter run folder (elm.stages.filter.old.report) and the finished-run guard (the refactor
guard, the byte-for-byte rebuild of the real Qwen3-32B run, is in ../test_pipeline.py)."""

import tempfile
from pathlib import Path

import pytest

from elm.common import runs
from elm.common.config import prepared_dir
from elm.stages.filter.old.runner import run_filter
from elm.stages.filter.old.report import summarize_old
from elm.stages.filter.results import BINS_FILE, GROUPS_FILE

pytestmark = pytest.mark.skipif(not (prepared_dir() / "papers_9108.csv").exists(),
                                reason="data/prepared is empty: run scripts/prepare/build_questions.py first")


class AlwaysABackend:
    name = "fake-always-a"

    def mc(self, question_text):
        return {"probs": {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0}, "chosen": "A", "answer_text": None}

    def open(self, title, year):
        return ""


@pytest.fixture()
def out_dir():
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix=".tmp_step1_") as d:
        yield Path(d)


def test_run_folder_gets_card_and_readme(out_dir):
    run_filter(AlwaysABackend(), out_dir, limit=4, modes=["random_field", "no_title"])
    card = runs.read_run_card(out_dir)
    assert card["status"] == "started" and card["settings"]["limit"] == 4
    assert card["git_commit"] is None or isinstance(card["git_commit"], str)

    summarize_old(out_dir, verbose=False)
    card = runs.read_run_card(out_dir)
    assert card["n_papers"] == 4 and card["mc_modes"] == ["random_field", "no_title"]
    assert card["requests"] == {"ok": 4 * 2 * 2 + 4, "failed_or_not_run": 0, "expected": 4 * 2 * 2 + 4}
    assert card["status"] == "complete" and len(card["result_sentences"]) == 3
    assert [e["file"].split("/")[-1] for e in card["inputs"]] == ["papers_9108.csv", "mc_random_field.jsonl", "mc_no_title.jsonl"]
    assert all(e["file"].startswith("data/prepared/") for e in card["inputs"])
    assert all(len(e["sha256"]) == 64 for e in card["inputs"] + card["prompts"])
    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    for part in ("## Result in 3 sentences", "### Columns of `mc_results.jsonl`", "| `cache_key` |",
                 "### MC mode `no_title`", "### Open question", "in the field of"):
        assert part in readme
    assert (out_dir / "bin_table.csv").exists()


def test_a_finished_run_under_data_runs_is_refused_before_anything_is_written(tmp_dir, monkeypatch):
    monkeypatch.setattr(runs, "path", lambda key: tmp_dir)                 # tmp_dir/runs/ plays data/runs/
    run = tmp_dir / "runs" / "filter" / "2026-10-14_fake-always-a_smoke2"
    run.mkdir(parents=True)
    run_filter(AlwaysABackend(), run, limit=2, modes=["random_field"])
    summarize_old(run, verbose=False)                                       # finishes it: status complete
    assert runs.read_run_card(run)["status"] == "complete"
    before = {n: (run / n).stat().st_mtime_ns for n in (GROUPS_FILE, BINS_FILE, runs.RUN_CARD)}
    with pytest.raises(runs.FinishedRunError, match="never rewritten"):
        summarize_old(run, verbose=False)
    with pytest.raises(runs.FinishedRunError):
        run_filter(AlwaysABackend(), run, limit=2, modes=["random_field", "no_title"])   # no new mode either
    assert {n: (run / n).stat().st_mtime_ns for n in before} == before
    summarize_old(run, write=False, verbose=False)                          # reading it is fine
