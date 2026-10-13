"""The gap run summary (elm.stages.gap.report) on hand-written results."""

import json

import pandas as pd

from elm.common import runs
from elm.stages.gap.report import summarize_gap
from elm.stages.gap.results import BIN_COLUMNS, BINS_FILE, RESULTS_FILE


def test_summary_table_card_and_readme(tmp_dir):
    rows = [{"paper_id": "a", "citation_bin": "257-512", "logp_true_total": -10.0, "logp_true_mean": -1.0,
             "n_tokens_true": 10, "logp_own_total": -4.0, "logp_own_mean": -0.5, "n_tokens_own": 8, "margin": -6.0},
            {"paper_id": "b", "citation_bin": "513-1024", "logp_true_total": -3.0, "logp_true_mean": -0.3,
             "n_tokens_true": 10, "logp_own_total": -5.0, "logp_own_mean": -0.6, "n_tokens_own": 8, "margin": 2.0}]
    (tmp_dir / RESULTS_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    table = summarize_gap(tmp_dir)
    assert list(table.index) == ["257-512", "513-1024", "all"]
    assert table.loc["all", "frac_true_more_likely"] == 0.5 and table.loc["all", "margin"] == -2.0
    written = pd.read_csv(tmp_dir / BINS_FILE)
    assert tuple(written.columns) == BIN_COLUMNS
    card = runs.read_run_card(tmp_dir)
    assert card["status"] == "complete" and card["n_papers"] == 2 and len(card["result_sentences"]) == 3
    assert "Step 1.5 (gap)" in (tmp_dir / "README.md").read_text(encoding="utf-8")
