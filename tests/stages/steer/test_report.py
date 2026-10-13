"""The steer run summary (elm.stages.steer.report) on hand-written results."""

import json

import pandas as pd
import pytest

from elm.common import runs
from elm.stages.steer.report import summarize_steer
from elm.stages.steer.results import BIN_COLUMNS, BINS_FILE, COMPARISON_COLUMNS, COMPARISON_FILE, RESULTS_FILE


def _row(vector, layer, alpha, pid, hr2, perfect):
    return {"vector": vector, "layer": layer, "alpha": alpha, "paper_id": pid, "citation_bin": "257-512",
            "split": "tune", "generated_text": "x", "m": 1, "h": 1, "u": 1, "hr2": hr2, "hr4": 0.5, "hr5": 0.5,
            "perfect": perfect, "n_names": 2, "logp_true_total": -5.0, "logp_true_mean": -0.5}


def test_comparison_against_the_baseline(tmp_dir):
    rows = [_row("none", -1, 0.0, "a", 0.8, 0), _row("none", -1, 0.0, "b", 0.6, 0),
            _row("v_mean", 4, 2.0, "a", 0.4, 1), _row("v_mean", 4, 2.0, "b", 0.6, 0)]
    (tmp_dir / RESULTS_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    runs.write_run_card(tmp_dir, settings={"split": "tune"})
    comp = summarize_steer(tmp_dir)
    assert comp.iloc[0]["vector"] == "v_mean" and comp.iloc[0]["d_hr2"] == pytest.approx(-0.2)     # most improved first
    assert tuple(pd.read_csv(tmp_dir / COMPARISON_FILE).columns) == COMPARISON_COLUMNS
    assert tuple(pd.read_csv(tmp_dir / BINS_FILE).columns) == BIN_COLUMNS
    card = runs.read_run_card(tmp_dir)
    assert card["status"] == "complete" and card["n_settings"] == 2 and "best: v_mean L4 a2" in card["one_line_result"]
