"""The tables and the README of a vectors run (elm.stages.vectors.report)."""

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from elm.common import runs  # noqa: E402
from elm.stages.vectors import report  # noqa: E402
from elm.stages.vectors.results import (CHECKS_FILE, MANIFEST_COLUMNS, MANIFEST_FILE, REAL, SHUFFLED,  # noqa: E402
                                        TYPICAL_NORM_FILE, manifest_rows)


def test_manifest_tables_and_readme(tmp_dir):
    rows = manifest_rows("vectors_mean.pt", "c1", REAL, "mean", 0, 12, torch.tensor([1.5, 2.0]), ["known"], "group", None)
    rows += manifest_rows("vectors_shuffled1.pt", "c1", SHUFFLED, "mean", 1, 12, torch.tensor([0.5, 0.6]), ["known"], "group", None)
    m = report.write_manifest(tmp_dir, rows)
    assert tuple(pd.read_csv(tmp_dir / MANIFEST_FILE).columns) == MANIFEST_COLUMNS and len(m) == 4
    typical = pd.DataFrame({"layer": [0, 1], "typical_norm": [10.0, 20.0], "last_prompt": [9.0, 19.0], "generated": [11.0, 21.0],
                            "n_papers": [2, 2], "n_positions": [8, 8]})
    checks = pd.DataFrame([{"check": "split_half", "method": "c1", "aggregation": "mean", "kind": k, "seed": 0, "subset": "all",
                            "layer": L, "value": v, "n": 3, "other": ""} for k, v in ((REAL, 0.9), (SHUFFLED, 0.1)) for L in (0, 1)])
    report.write_table(tmp_dir, TYPICAL_NORM_FILE, typical)
    report.write_table(tmp_dir, CHECKS_FILE, checks)
    runs.write_run_card(tmp_dir, date="2026-10-14", step="vectors", model="tiny", status="started")
    card = report.finish(tmp_dir, "c1", m, typical, checks, "diffs_c1.pt", n_build=12, n_tune=3, n_skipped=1, n_fallback=0,
                         wmean_info={"tau": 0.5, "n_eff": 9.0, "n_missing": 2}, negatives="build_pool", leakage=0.25,
                         n_held_out=8, n_short_lists=1)
    assert card["status"] == "complete" and card["n_papers"] == 12 and card["n_vectors"] == 2
    assert card["leakage_share_build_texts"] == 0.25 and card["n_held_out_papers"] == 8 and card["n_build_short_lists"] == 1
    assert "real 0.90, shuffled 0.10" in card["one_line_result"] and "tau 0.5" in card["result_sentences"][1]
    assert "build part only" in card["one_line_result"] and "8 tune + test papers 0.250" in card["one_line_result"]
    assert "1 with fewer than usual" in card["result_sentences"][0]
    text = (tmp_dir / "README.md").read_text(encoding="utf-8")
    for needle in ("`vectors_mean.pt`", "`vectors_shuffled1.pt`", "`diffs_c1.pt`", "`build_false_lists.jsonl`",
                   "## Natural norm per layer", "## Checks", "## Typical hidden-state norm per layer", "Build papers: 12",
                   "leakage share"):
        assert needle in text
    card = report.finish(tmp_dir, "c1", m, typical, checks, "diffs_c1.pt", n_build=12, n_tune=3, n_skipped=1, n_fallback=0,
                         wmean_info=None)                                                   # no held-out papers: unknown
    assert card["leakage_share_build_texts"] is None and "unknown" in card["one_line_result"]
