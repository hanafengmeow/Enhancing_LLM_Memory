"""Reading a lists run back: the options by paper, and what the loader refuses."""

import json

import pytest

from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import UpstreamError

from starts_choice.lists.pipeline import run_lists
from starts_choice.lists.results import (CANDIDATE_COLUMNS, FLAG_MEANING, FLAGGED_COLUMNS, OPTION_COLUMNS, load_options,
                                         run_readme)


def test_the_options_are_read_back_by_paper(judged, lists_exp):
    judged()
    run = run_lists(lists_exp())
    got = load_options(run)
    assert sorted(got["options"]) == ["p1", "p2", "p3", "p4", "p5", "p6"]
    assert [o["text"] for o in got["options"]["p1"]] == ["Ann Lee, Bo Park", "Quin Wrong", "Ann Lee"]
    assert got["card"]["written"]["options"] == sum(len(v) for v in got["options"].values())
    text = (run / "README.md").read_text()
    assert all(f"`{c}`" in text for c in [*CANDIDATE_COLUMNS, *OPTION_COLUMNS, *FLAGGED_COLUMNS, *FLAG_MEANING]) and "status: complete" in text
    assert run_readme({"run_id": "x"}).startswith("# x")


def test_a_run_that_does_not_hold_what_it_recorded_is_refused(judged, lists_exp, copy_root):
    judged()
    run = run_lists(lists_exp())
    with pytest.raises(UpstreamError, match="not a run of the lists step"):
        load_options(next(p for p in (copy_root / "data" / "runs" / "judge").iterdir()))
    import gzip
    rows = list(iter_jsonl_resume(run / "options.jsonl"))

    def write(rows):
        with gzip.open(run / "options.jsonl.gz", "wt", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
    write(rows[:-1])
    with pytest.raises(UpstreamError, match="run.json recorded"):
        load_options(run)
    write([{**r, "option": r["option"] + 1} if i == 1 else r for i, r in enumerate(rows)])
    with pytest.raises(UpstreamError, match="option 3 of paper p1 is out of order"):
        load_options(run)
    write(rows)
    card = json.loads((run / "run.json").read_text())
    (run / "run.json").write_text(json.dumps({**card, "status": "started"}))
    with pytest.raises(UpstreamError, match="no complete lists run"):
        load_options(run)
    (run / "run.json").write_text(json.dumps(card))
    (run / "options.jsonl.gz").unlink()
    with pytest.raises(UpstreamError, match="has no options.jsonl.gz here"):
        load_options(run)


def test_every_column_and_flag_is_in_the_step_readme():
    import re
    from pathlib import Path
    text = (Path(__file__).resolve().parents[2] / "src" / "starts_choice" / "lists" / "README.md").read_text()
    metrics = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", text, re.S | re.M).group(1)
    assert not {*CANDIDATE_COLUMNS, *OPTION_COLUMNS, *FLAGGED_COLUMNS} - set(re.findall(r"`([a-z_]+)`", metrics))
    assert not set(FLAG_MEANING) - set(re.findall(r"`([a-z_]+)`", text))
