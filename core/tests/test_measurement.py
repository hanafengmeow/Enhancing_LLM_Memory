"""The copied core measures what src/elm measured (2026-10-27), on the copied inputs of core/data/inputs/ only
(manifest.csv: their sources and sha256): the Step 1 prompt byte for byte, and the 9,108 stored Step 1 greedy answers
re-scored to their stored panel. (The random directions and the CAA test's numbers were checked once, when the core
was copied: core/README.md, "Copy check".)"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from shared_core.authorship.metrics.panel import panel
from shared_core.authorship.papers import load_papers
from shared_core.common.config import CONFIG_DIR

INPUTS = Path(__file__).resolve().parents[1] / "data" / "inputs"
# config/prompts/open_question.json at Step 1's code commit cc275a7 (filter/2026-10-15_qwen3-32b_v3-measure-a100 run.json)
STEP1_PROMPT_SHA256 = "611c755bd69f014ed1a24427e0cf789c81577ec20149c12eb058778a34df1a61"
PANEL_FIELDS = ("parse_class", "names", "m", "h", "u", "hr2", "fa1", "first_is_any_true", "exact", "n_names")


def test_the_open_question_prompt_is_step1s():
    assert hashlib.sha256((CONFIG_DIR / "prompts" / "open_question.json").read_bytes()).hexdigest() == STEP1_PROMPT_SHA256


def test_step1_answers_score_to_the_stored_panel():
    authors = {p["paper_id"]: p["authors"] for p in load_papers(INPUTS / "papers_9108.csv")}
    bad, n = [], 0
    for line in (INPUTS / "step1_open_results.jsonl").open(encoding="utf-8"):
        row, n = json.loads(line), n + 1
        got = panel(authors[row["paper_id"]], row["generated_text"], row["finish_reason"])
        bad += [(row["paper_id"], f) for f in PANEL_FIELDS if got[f] != row[f]]
    assert n == 9108 and not bad, bad[:10]
