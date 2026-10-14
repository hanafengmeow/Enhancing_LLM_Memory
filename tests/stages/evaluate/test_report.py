"""Writing an evaluate run (elm.stages.evaluate.report): the tables, the run card with the pre-registration
sha256, and the README, from hand-written tables."""

import pandas as pd
import pytest

from elm.common import runs
from elm.common.files import sha256_file
from elm.stages.evaluate import report
from elm.stages.evaluate.results import BIN_COLUMNS, GROUP_COLUMNS, PAPER_COLUMNS, TEST_COLUMNS, TESTS_FILE, load_tests


def _tables():
    tests = pd.DataFrame([{"run": "steer/x", "setting_id": "real-c1-mean-L4-a0.1-p1gen-plus", "group": "target", "variant": "all",
                           "metric": "info", "comparison": "baseline", "n": 4, "statistic": 0.5, "p": 0.01, "ci_low": 0.2,
                           "ci_high": 0.8, "rank": 0, "n_controls": 2, "share_helped": 0.75, "share_hurt": 0.0}], columns=list(TEST_COLUMNS))
    groups = pd.DataFrame([{"run": "steer/x", "setting_id": "real-c1-mean-L4-a0.1-p1gen-plus", "kind": "real", "group": "target",
                            "variant": "all", "n": 4, "info": 0.75, "truth": 1.0, "truth_x_info": 0.75, "f1": 0.8, "hr2": 0.2, "fa1": 0.75,
                            "first_is_any_true": 0.75, "first_author_anywhere": 0.75, "exact": 0.75, "n_names": 2.0, "m": 1.5, "h": 0.5,
                            "u": 0.5, "m_chance": 1.5, "refusal_share": 0.0, "preamble_share": 0.0, "cut_off_share": 0.0}],
                          columns=list(GROUP_COLUMNS))
    papers = pd.DataFrame([{"run": "steer/x", "paper_id": "p02", "setting_id": "baseline"}], columns=list(PAPER_COLUMNS))
    return {"tests": tests, "groups": groups, "bins": pd.DataFrame(columns=list(BIN_COLUMNS)), "papers": papers}


def test_write_run(tmp_dir):
    prereg = tmp_dir / "prereg.md"
    prereg.write_text("rule\n", encoding="utf-8")
    settings = {"step": "evaluate", "steer_runs": ["steer/x"], "label_run": "label/y"}
    card = report.write_run(tmp_dir / "run", _tables(), settings, "tiny", ["label/y", "steer/x"], prereg, variant="all")
    assert card["status"] == "complete" and card["prereg"]["sha256"] == sha256_file(prereg) and card["n_papers"] == 1
    assert "real-c1-mean-L4-a0.1-p1gen-plus" in card["one_line_result"] and "rank 0 of 2" in card["one_line_result"]
    assert tuple(load_tests(tmp_dir / "run").columns) == TEST_COLUMNS and (tmp_dir / "run" / TESTS_FILE).exists()
    text = (tmp_dir / "run" / "README.md").read_text(encoding="utf-8")
    assert "## Tests on the target group" in text and "real-c1-mean-L4-a0.1-p1gen-plus" in text
    assert runs.read_run_card(tmp_dir / "run")["settings"] == settings
    assert report.prereg_entry(None) == {}
    with pytest.raises(runs.UpstreamError, match="pre-registration"):
        report.prereg_entry(tmp_dir / "missing.md")
