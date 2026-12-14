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


def test_a_run_card_written_before_the_options_step_is_read_with_today_s_names(data_root):
    """Until 2026-12-08 a choose run asked about a lists run only (lists_tag, lists_run) and read no word; its card is
    read as a lists-options run without first words, and a card of today is left as it is."""
    from starts_choice.choose.results import recorded
    old = {"model": "qwen3-32b", "lists_tag": "starts-first8-v3", "lists_run": "lists/2026-12-01_qwen3-32b_starts-first8-v3",
           "prompt": "mc_choose_lists_v2.txt", "n_orders": 4, "seed": 42}
    new = recorded(old)
    assert new == {"model": "qwen3-32b", "prompt": "mc_choose_lists_v2.txt", "n_orders": 4, "seed": 42, "options_step": "lists",
                   "options_tag": "starts-first8-v3", "options_run": "lists/2026-12-01_qwen3-32b_starts-first8-v3", "first_words": []}
    assert recorded(new) == new and "lists_tag" in old                          # today's card unchanged; the input not touched
    d = _run(data_root, GOOD)
    card = json.loads((d / "run.json").read_text())
    (d / "run.json").write_text(json.dumps({**card, "settings": {**card["settings"], "lists_tag": "l", "lists_run": "lists/x"}}))
    s = load_run(d)["card"]["settings"]
    assert (s["options_step"], s["options_tag"], s["options_run"], s["first_words"]) == ("lists", "l", "lists/x", []) and "lists_run" not in s
    assert "lists/x (a lists run)" in run_readme({"run_id": "x", "settings": {"lists_tag": "l", "lists_run": "lists/x"}})


def test_a_reader_keeps_only_the_columns_it_names(data_root):
    """Scoring needs the written answer, not the token lists: with ``columns`` a row keeps those columns only, and
    every check of the run is made all the same (they read the whole row before it is cut down)."""
    rows = [{**r, "generated_text": "1", "finish_reason": "stop", "token_ids": [9] * 500, "token_logps": [-0.1] * 500} for r in GOOD]
    d = _run(data_root, rows)
    got = load_run(d, columns=("paper_id", "order", "generated_text", "finish_reason"))
    assert got["questions"]["p1"] == [{"paper_id": "p1", "order": o, "generated_text": "1", "finish_reason": "stop"} for o in (0, 1)]
    assert load_run(d)["questions"]["p1"][0]["token_ids"] == [9] * 500               # without columns: the row as stored
    (d / "questions.jsonl.gz").unlink()
    with gzip.open(d / "questions.jsonl.gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in [rows[0], {**rows[1], "shown": [1, 3, 4]}, *rows[2:]])
    with pytest.raises(UpstreamError, match="shows other options than the paper's first order"):
        load_run(d, columns=("paper_id", "generated_text"))                             # checked although shown is not kept
    (d / "questions.jsonl.gz").unlink()
    with gzip.open(d / "questions.jsonl.gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in GOOD)
    with pytest.raises(KeyError):
        load_run(d, columns=("generated_text",))                                        # a column the rows do not hold


def _shard(root: Path, tag: str, k: int, n: int, rows: list[dict], date="2026-12-09", status="complete", not_asked=0) -> Path:
    d = root / "data" / "runs" / "choose" / f"{date}_qwen3-32b_{tag}-s{k}of{n}"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({
        "run_id": d.name, "status": status, "settings": {"n_orders": 2, "options_step": "people", "shard": {"k": k, "n": n}, "n_papers": 1},
        "written": {"questions": len(rows), "papers": len({r["paper_id"] for r in rows}), "papers_not_asked": not_asked}}))
    if rows:
        with gzip.open(d / "questions.jsonl.gz", "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    return d


def test_named_shards_are_read_alone_and_an_incomplete_set_is_refused(data_root):
    """Shards 1 and 3 of 3 are there, shard 2 only as a started folder: all three are refused; the reader that names
    1 and 3 gets their papers (p1, p3), columns cut down, and a named shard whose papers are not its share is refused.
    The complete folder of a shard under two dates is the one read."""
    from starts_choice.choose.results import load_shards
    ids = ["p1", "p2", "p3"]
    one = _shard(data_root, "n", 1, 3, [_row("p1", 0, [1, 2]), _row("p1", 1, [2, 1])])
    _shard(data_root, "n", 1, 3, [], date="2026-12-08", status="started")                # the same shard, an earlier try
    _shard(data_root, "n", 2, 3, [], status="started")
    three = _shard(data_root, "n", 3, 3, [_row("p3", 0, [1])])
    with pytest.raises(UpstreamError, match="shard 2 of 3 is incomplete"):
        load_shards("n", 3, "qwen3-32b", ids)
    got = load_shards("n", 3, "qwen3-32b", ids, columns=("order",), only=[1, 3])
    assert got["runs"] == [f"choose/{one.name}", f"choose/{three.name}"] and got["ignored"] == ["choose/2026-12-08_qwen3-32b_n-s1of3"]
    assert got["questions"] == {"p1": [{"order": 0}, {"order": 1}], "p3": [{"order": 0}]}
    with pytest.raises(UpstreamError, match="not exactly the 1 of shard 1 of 3 of the input"):
        load_shards("n", 3, "qwen3-32b", ["p9", "p2", "p3"], only=[1])


def test_check_questions_fits_the_choose_runs_to_the_options_a_reader_has():
    """The evaluate step's check, here for every reader: other input files, another options run, a question showing
    other options than the paper's, a paper with enough options and no question (the names question asks from one
    option on: ``min_asked`` 1)."""
    from starts_choice.choose.results import MIN_ASKED, OPTION_STEPS, check_questions
    options = {"p1": [{"option": 1}, {"option": 2}], "p2": [{"option": 1}]}
    choose = {"settings": {"papers_sha256": ["a"], "options_run": "people/x"}, "questions": {"p1": [{"order": 0, "shown": [2, 1]}]}}
    check_questions("people/x", choose, options, ["a"], ["p1", "p2", "p3"])               # the list question: p2 has one option, not asked
    assert MIN_ASKED == 2 and OPTION_STEPS["people"] == 1
    with pytest.raises(UpstreamError, match="1 paper\\(s\\) have 1 options or more and no question .*the first: p2, 1 options"):
        check_questions("people/x", choose, options, ["a"], ["p1", "p2", "p3"], min_asked=OPTION_STEPS["people"])
    with pytest.raises(UpstreamError, match="input files with the sha256 \\['a'\\], the input files read here have \\['b'\\]"):
        check_questions("people/x", choose, options, ["b"], ["p1"])
    with pytest.raises(UpstreamError, match="asked about people/x, the lists run read here is people/y"):
        check_questions("people/y", choose, options, ["a"], ["p1"])
    with pytest.raises(UpstreamError, match="paper p1, order 0: the question shows the options \\[1, 2\\]"):
        check_questions("people/x", choose, {"p1": [{"option": 1}]}, ["a"], ["p1"])
