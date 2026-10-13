"""Writing a filter run folder (elm.stages.filter.report), and the refactor guard: the real
Qwen3-32B run's summaries are rebuilt byte for byte."""

import filecmp
import shutil
import tempfile
from pathlib import Path

import pytest

from elm.common import runs
from elm.common.config import prepared_dir, runs_dir
from elm.stages.filter.runner import run_filter
from elm.stages.filter.report import summarize_run
from elm.stages.filter.results import BINS_FILE, GROUPS_FILE, MC_FILE, OPEN_FILE

REAL_RUN = runs_dir("filter") / "2026-10-05_qwen3-32b_full"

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

    summarize_run(out_dir, verbose=False)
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


@pytest.mark.skipif(not (REAL_RUN / MC_FILE).exists(), reason="the Qwen3-32B filter run is not on this machine")
def test_rebuild_of_the_real_run_summary_is_byte_identical(out_dir):
    for name in (MC_FILE, OPEN_FILE, runs.RUN_CARD):
        shutil.copy(REAL_RUN / name, out_dir / name)
    summarize_run(out_dir, verbose=False)
    for name in (GROUPS_FILE, BINS_FILE):
        assert filecmp.cmp(out_dir / name, REAL_RUN / name, shallow=False), name
