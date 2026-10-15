"""The gap run summary (elm.stages.gap.report) on hand-written candidate rows: the per-bin means, the status
from the planned counts, the README, and a torn last line of a run being written."""

import json

import pandas as pd
import pytest

from elm.authorship.papers import load_candidate_papers
from elm.common import runs
from elm.common.config import prepared_dir
from elm.stages.gap.report import summarize_candidates
from elm.stages.gap.results import AUTHOR_FIRST_KIND, BIN_COLUMNS, BINS_FILE, CANDIDATE_LOGP_FILE, LIST_KIND

pytestmark = pytest.mark.skipif(not (prepared_dir() / "papers_9108.csv").exists(), reason="data/prepared is empty")


def _row(pid, kind, index, logp):
    return {"paper_id": pid, "kind": kind, "candidate_index": index, "text": "x", "n_names": len(logp), "truncated": 0,
            "token_ids": [1] * len(logp), "per_token_logp": logp, "token_offsets": [[i, i + 1] for i in range(len(logp))],
            "per_name_logp": logp, "fallback_join": 0}


def _write(run_dir, rows, torn=""):
    (run_dir / CANDIDATE_LOGP_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows) + torn, encoding="utf-8")


def test_summary_table_status_and_readme(tmp_dir):
    """Paper a: true list [-1, -2], false teams [-3, -4] and [-5], own first name -0.5, one author_first row;
    paper b: true [-2], one false team [-1] (a false team is likelier: true_best 0). Means per bin and paper."""
    a, b = (p["paper_id"] for p in load_candidate_papers(2))
    rows = [_row(a, LIST_KIND, 0, [-1.0, -2.0]), _row(a, LIST_KIND, 1, [-3.0, -4.0]), _row(a, LIST_KIND, 2, [-5.0]),
            _row(a, LIST_KIND, -1, [-0.5]), _row(a, AUTHOR_FIRST_KIND, 0, [-1.0]),
            _row(b, LIST_KIND, 0, [-2.0]), _row(b, LIST_KIND, 1, [-1.0])]
    _write(tmp_dir, rows)
    runs.write_run_card(tmp_dir, status=runs.STARTED, expected={"papers": 2, "rows": len(rows)})
    table = summarize_candidates(tmp_dir)
    assert tuple(pd.read_csv(tmp_dir / BINS_FILE).columns) == BIN_COLUMNS
    al = table.loc["all"]
    assert al["n"] == 2 and al["n_lists"] == pytest.approx((3 + 2) / 2)          # the own name (-1) is not a list here
    assert al["true_pos1_logp"] == pytest.approx((-1 - 2) / 2) and al["false_pos1_logp"] == pytest.approx((-4 + -1) / 2)
    assert al["true_best_%"] == pytest.approx(50.0) and al["own_pos1_logp"] == pytest.approx(-0.5)
    card = runs.read_run_card(tmp_dir)
    assert card["status"] == runs.COMPLETE and card["requests"]["ok"] == {"papers": 2, "rows": 7}
    readme = (tmp_dir / "README.md").read_text(encoding="utf-8")
    assert "gap (plan v3 step 1.5)" in readme and "| `truncated` |" in readme and "status: complete" in readme


def test_a_torn_last_line_is_left_out_and_the_run_stays_partial(tmp_dir, capsys):
    a = load_candidate_papers(1)[0]["paper_id"]
    rows = [_row(a, LIST_KIND, 0, [-1.0]), _row(a, LIST_KIND, 1, [-2.0])]
    _write(tmp_dir, rows, torn='{"paper_id": "' + a + '", "kind": "li')             # a job killed mid-write
    runs.write_run_card(tmp_dir, status=runs.STARTED, expected={"papers": 1, "rows": 3})
    summarize_candidates(tmp_dir)
    assert runs.read_run_card(tmp_dir)["status"] == runs.PARTIAL and runs.read_run_card(tmp_dir)["requests"]["ok"]["rows"] == 2
    assert "torn last line" in capsys.readouterr().out
    assert (tmp_dir / CANDIDATE_LOGP_FILE).read_text(encoding="utf-8").endswith('"kind": "li')   # a reader never repairs the file
    empty = tmp_dir / "empty"
    empty.mkdir()
    assert summarize_candidates(empty).empty and runs.read_run_card(empty) is None
