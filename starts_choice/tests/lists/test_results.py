"""Reading a lists run back: the options and the candidates by paper, and what the loaders refuse."""

import json

import pytest

from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import UpstreamError

from starts_choice.lists.pipeline import run_lists
from starts_choice.lists.results import (CANDIDATE_COLUMNS, FLAG_MEANING, FLAGGED_COLUMNS, OPTION_COLUMNS, load_candidates,
                                         load_options, run_readme)


def test_the_options_are_read_back_by_paper(judged, lists_exp):
    judged()
    run = run_lists(lists_exp())
    got = load_options(run)
    assert sorted(got["options"]) == ["p1", "p2", "p3", "p4", "p5", "p6"]
    assert [o["text"] for o in got["options"]["p1"]] == ["Ann Lee, Bo Park", "Quin Wrong", "Ann Lee"]
    assert got["card"]["written"]["options"] == sum(len(v) for v in got["options"].values())
    cut = load_options(run, columns=("option", "names"))                  # a reader that scores an option keeps these alone
    assert cut["options"]["p1"] == [{"option": i, "names": o["names"]} for i, o in enumerate(got["options"]["p1"], start=1)]
    assert sorted(cut["options"]) == sorted(got["options"]) and cut["card"] == got["card"]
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


def test_the_candidates_are_read_back_by_paper(judged, lists_exp):
    """Every candidate of the pool, in an option or not, in the order of its number; p1's 4 candidates (the stored
    samples), candidate 1 "A. Lee; B. Park" in option 1 with its own names."""
    judged()
    run = run_lists(lists_exp())
    got = load_candidates(run)
    assert sorted(got["candidates"]) == ["p1", "p2", "p3", "p4", "p5", "p6"]
    assert all([r["candidate"] for r in rows] == list(range(len(rows))) for rows in got["candidates"].values())
    p1 = got["candidates"]["p1"]
    assert len(p1) == 4 and all(list(r) == list(CANDIDATE_COLUMNS) for r in p1)
    assert (p1[1]["names"], p1[1]["option"]) == (["A. Lee", "B. Park"], 1)
    assert sum(len(v) for v in got["candidates"].values()) == got["card"]["written"]["candidates"]


def test_a_run_whose_candidates_do_not_hold_what_it_recorded_is_refused(judged, lists_exp, copy_root):
    judged()
    run = run_lists(lists_exp())
    with pytest.raises(UpstreamError, match="not a run of the lists step"):
        load_candidates(next(p for p in (copy_root / "data" / "runs" / "judge").iterdir()))
    import gzip
    rows = list(iter_jsonl_resume(run / "candidates.jsonl"))

    def write(rows):
        with gzip.open(run / "candidates.jsonl.gz", "wt", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
    n = len(rows)
    write(rows[:-1])                                                     # a row fewer
    with pytest.raises(UpstreamError, match=f"{n - 1} candidates of 6 papers, run.json recorded {n} of 6"):
        load_candidates(run)
    write([r for r in rows if r["paper_id"] != "p6"])                    # a paper fewer
    with pytest.raises(UpstreamError, match="of 5 papers, run.json recorded"):
        load_candidates(run)
    write([{**r, "candidate": r["candidate"] + 1} if i == 1 else r for i, r in enumerate(rows)])
    with pytest.raises(UpstreamError, match="candidate 2 of paper p1 is out of order in candidates.jsonl"):
        load_candidates(run)
    write([*rows[:2], rows[1], *rows[2:]])                               # a duplicate row
    with pytest.raises(UpstreamError, match="candidate 1 of paper p1 is out of order"):
        load_candidates(run)
    write(rows)
    card = json.loads((run / "run.json").read_text())
    (run / "run.json").write_text(json.dumps({**card, "written": {}}))   # an empty record is no pass
    with pytest.raises(UpstreamError, match="run.json recorded None of None"):
        load_candidates(run)
    (run / "run.json").write_text(json.dumps(card))
    assert len(load_candidates(run)["candidates"]) == 6
    (run / "candidates.jsonl.gz").unlink()
    with pytest.raises(UpstreamError, match="has no candidates.jsonl.gz here; fetch it"):
        load_candidates(run)


def test_every_column_and_flag_is_in_the_step_readme():
    import re
    from pathlib import Path
    text = (Path(__file__).resolve().parents[2] / "src" / "starts_choice" / "lists" / "README.md").read_text()
    metrics = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", text, re.S | re.M).group(1)
    assert not {*CANDIDATE_COLUMNS, *OPTION_COLUMNS, *FLAGGED_COLUMNS} - set(re.findall(r"`([a-z_]+)`", metrics))
    assert not set(FLAG_MEANING) - set(re.findall(r"`([a-z_]+)`", text))
