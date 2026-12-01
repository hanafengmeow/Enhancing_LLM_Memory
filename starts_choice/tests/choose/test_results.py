"""Reading a choose run back, and that its columns are documented."""

import gzip
import json
import re
from pathlib import Path

import pytest

from shared_core.common.runs import UpstreamError

from starts_choice.choose.results import QUESTION_COLUMNS, load_run, run_readme

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/


def _row(pid, order, shown):
    return {"paper_id": pid, "order": order, "shift": order, "shown": shown, "n_options": len(shown)}


def _run(root: Path, rows: list[dict], status="complete", written=None, n_orders=2) -> Path:
    d = root / "data" / "runs" / "choose" / "2026-12-01_qwen3-32b_x"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"run_id": d.name, "status": status, "settings": {"n_orders": n_orders},
                                            "written": {"questions": len(rows) if written is None else written}}))
    with gzip.open(d / "questions.jsonl.gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return d


GOOD = [_row("p1", 0, [2, 1, 3]), _row("p1", 1, [1, 3, 2]), _row("p2", 0, [1, 2]), _row("p2", 1, [2, 1])]


def test_the_questions_are_read_back_by_paper(data_root):
    d = _run(data_root, GOOD)
    got = load_run(f"choose/{d.name}")
    assert list(got["questions"]) == ["p1", "p2"] and [r["order"] for r in got["questions"]["p1"]] == [0, 1]
    with pytest.raises(UpstreamError, match="not a run of the choose step"):
        load_run("lists/x")
    assert run_readme({"run_id": "x"}).startswith("# x")


@pytest.mark.parametrize("rows, kw, message", [
    ([GOOD[1], GOOD[0], *GOOD[2:]], {}, "order 1 of paper p1 is out of order"),
    ([GOOD[0], _row("p1", 1, [1, 3, 4]), *GOOD[2:]], {}, "shows other options than the paper's first order"),
    ([_row("p1", 0, [1, 1, 2]), GOOD[1]], {}, "does not show 3 different options"),
    ([{**GOOD[0], "n_options": 4}, GOOD[1]], {}, "does not show 4 different options"),
    (GOOD[:1] + GOOD[2:], {}, "paper p1 has 1 orders, 2 are the rotations of 3 options"),
    (GOOD, {"written": 5}, "4 question rows, run.json recorded 5"),
    (GOOD, {"status": "started"}, "no complete choose run")])
def test_a_run_that_does_not_fit_is_refused(data_root, rows, kw, message):
    d = _run(data_root, rows, **kw)
    with pytest.raises(UpstreamError, match=message):
        load_run(d)


def test_a_run_without_its_row_file_says_how_to_fetch_it(data_root):
    d = _run(data_root, GOOD)
    (d / "questions.jsonl.gz").unlink()
    with pytest.raises(UpstreamError, match="has no questions.jsonl.gz here; fetch it"):
        load_run(d)


def test_every_column_is_in_the_step_readme_s_metrics_table():
    text = (FOLDER / "src" / "starts_choice" / "choose" / "README.md").read_text()
    metrics = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", text, re.S | re.M).group(1)
    assert not set(QUESTION_COLUMNS) - set(re.findall(r"`([a-z_]+)`", metrics))
