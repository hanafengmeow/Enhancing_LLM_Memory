"""How an answer run is read back: the names, one run's rows (candidates per paper, lists and questions per paper and
menu), a set of shard runs read as one and every way they can fail to fit, the input readers, and the columns'
documentation. The runs are the ``answered`` fixture's: the ordinary pool of the six made-up papers, 4 candidates a
paper, menus 2 and 4, 2 orders, in 2 shards (p1, p3, p5 and p2, p4, p6)."""

import gzip
import json
import re
import shutil
from pathlib import Path

import pytest

from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError, UpstreamError, read_run_card, run_ref

from starts_choice.answer import results
from starts_choice.answer.results import (CANDIDATE_COLUMNS, LIST_COLUMNS, QUESTION_COLUMNS, load_input, load_inputs,
                                          load_run, load_shards, pool_label, run_readme, shard_runs, shard_tag)

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/
IDS = ["p1", "p2", "p3", "p4", "p5", "p6"]
COLUMNS = {"candidates": CANDIDATE_COLUMNS, "lists": LIST_COLUMNS, "questions": QUESTION_COLUMNS}


def _edit_card(run: Path, change) -> None:
    card = json.loads((run / "run.json").read_text())
    change(card)
    (run / "run.json").write_text(json.dumps(card))


def _edit_rows(run: Path, name: str, change) -> None:
    """Rewrite a run's ``<name>.jsonl.gz`` (JSON lines, gzip) with its rows after ``change(rows)``, which edits the list
    in place."""
    file = run / f"{name}.jsonl.gz"
    with gzip.open(file, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    change(rows)
    with gzip.open(file, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


@pytest.fixture
def runs(answered, copy_root):
    """The two shard runs' folders in a copy of the data root that the test may change."""
    return [copy_root / "data" / "runs" / "answer" / r.name for r in answered[1]]


def test_names():
    assert pool_label("starts", 8) == "starts@8" and results.ARMS == ("ordinary", "starts") and results.STEP == "answer"
    assert shard_tag("test-v3", (2, 4)) == "test-v3-s2of4" and shard_tag("test-v3", None) == "test-v3"
    files = (results.CANDIDATES_FILE, results.LISTS_FILE, results.QUESTIONS_FILE)
    assert files == ("candidates.jsonl", "lists.jsonl", "questions.jsonl")


def test_load_run_gives_the_rows_by_paper_and_menu(runs):
    """Shard 1 of 2. Paper p1's four stored samples are "Ann Lee; Bo Park", "A. Lee; B. Park", "Quin Wrong", "Ann Lee":
    menu 2 (the first two) is one list, so it was not asked; menu 4 has three lists and was asked in 2 orders."""
    run = load_run(run_ref(runs[0]))
    assert sorted(run["candidates"]) == sorted(run["lists"]) == sorted(run["questions"]) == ["p1", "p3", "p5"]
    assert run["card"]["settings"]["shard"] == {"k": 1, "n": 2} and run["card"]["settings"]["pool"] == "ordinary"
    cands = run["candidates"]["p1"]
    assert [(c["candidate"], c["sample_index"], c["text"]) for c in cands] == \
        [(0, 0, "Ann Lee; Bo Park"), (1, 1, "A. Lee; B. Park"), (2, 2, "Quin Wrong"), (3, 3, "Ann Lee")]
    assert all(set(c) == set(CANDIDATE_COLUMNS) and c["pool"] == "ordinary" and c["start"] is None for c in cands)
    lists = run["lists"]["p1"]
    assert list(lists) == [2, 4] and all(set(lst) == set(LIST_COLUMNS) for k in lists for lst in lists[k])
    assert [(lst["list_id"], lst["members"], lst["option"]) for lst in lists[2]] == [(0, [0, 1], "Ann Lee, Bo Park")]
    assert [(lst["list_id"], lst["members"], lst["option"]) for lst in lists[4]] == \
        [(0, [0, 1], "Ann Lee, Bo Park"), (1, [2], "Quin Wrong"), (2, [3], "Ann Lee")]
    assert list(run["questions"]["p1"]) == [4] and list(run["questions"]["p5"]) == [2, 4]
    for pid, menus in run["questions"].items():
        for k, asked in menus.items():
            assert [q["order"] for q in asked] == [0, 1] and all(set(q) == set(QUESTION_COLUMNS) for q in asked)
            assert all(sorted(q["shown"]) == [lst["list_id"] for lst in run["lists"][pid][k]] for q in asked)
            assert all((q["paper_id"], q["pool"], q["k"], q["n_options"]) == (pid, "ordinary", k, len(q["shown"])) for q in asked)
    assert load_run(runs[0]) == run                                             # by its folder: the same rows


def test_load_run_refuses_what_is_not_a_complete_answer_run(runs):
    with pytest.raises(UpstreamError, match="not a run of the answer step"):
        load_run("evaluate/x")
    with pytest.raises(UpstreamError, match="no complete answer run"):
        load_run("answer/2000-01-01_qwen3-32b_nothing")
    _edit_card(runs[0], lambda c: c.update(status="started"))
    with pytest.raises(UpstreamError, match="no complete answer run there \\(run.json status 'started'\\)"):
        load_run(run_ref(runs[0]))


@pytest.mark.parametrize("name", ["candidates", "lists", "questions"])
def test_load_run_refuses_a_run_with_a_file_missing(runs, name):
    """The row files are not in git: a complete run whose file was not fetched is refused, with the command to fetch."""
    (runs[0] / f"{name}.jsonl.gz").unlink()
    with pytest.raises(UpstreamError, match=f"has no {name}.jsonl.gz here; fetch it: .*fetch.py --experiment starts_choice"):
        load_run(run_ref(runs[0]))


def _swap(rows):
    rows[1], rows[2] = rows[2], rows[1]


@pytest.mark.parametrize("name, change, message", [
    ("candidates", lambda rows: rows[0].update(pool="starts"), "a row of pool 'starts' in a run of pool 'ordinary'"),
    ("lists", lambda rows: rows[-1].update(pool="starts"), "a row of pool 'starts' in a run of pool 'ordinary'"),
    ("questions", lambda rows: rows[0].update(pool="greedy"), "a row of pool 'greedy' in a run of pool 'ordinary'"),
    ("candidates", _swap, "candidate 2 of paper p1 is out of order in candidates.jsonl"),
    ("candidates", lambda rows: rows.pop(1), "candidate 2 of paper p1 is out of order in candidates.jsonl"),      # one missing
    ("candidates", lambda rows: rows.append(dict(rows[0])), "candidate 0 of paper p1 is out of order"),           # one twice
    ("candidates", lambda rows: rows.pop(0), "candidate 1 of paper p1 is out of order"),                       # the first missing
    ("lists", lambda rows: rows.insert(1, dict(rows[0])), "list_id 0 of paper p1 is out of order in lists.jsonl"),
    ("lists", lambda rows: rows[0].update(list_id=1), "list_id 1 of paper p1 is out of order in lists.jsonl"),
    ("questions", lambda rows: rows.append(dict(rows[-1])), "order 1 of paper p5 is out of order in questions.jsonl"),
    ("questions", lambda rows: rows.pop(0), "order 1 of paper p1 is out of order in questions.jsonl"),
    ("lists", lambda rows: rows.clear(), "0 lists rows, run.json recorded 13"),                                # an emptied file
    ("questions", lambda rows: rows.clear(), "0 questions rows, run.json recorded 8"),
    ("lists", lambda rows: rows[-1].update(paper_id="p2", list_id=0), "lists of paper p2 without its candidates"),
    ("lists", lambda rows: rows[-1].update(k=3, list_id=0), "of a menu other than"),
    ("lists", lambda rows: rows[0].update(members=[0, 2]), "paper p1, menu 2, names a candidate outside the menu"),
    ("questions", lambda rows: rows[0].update(shown=[7, 8, 9]), "paper p1, menu 4: 2 questions for 3 lists"),   # no such lists
    ("questions", lambda rows: rows[0].update(shown=[0, 0, 1]), "each showing every list once")])
def test_load_run_refuses_rows_that_do_not_fit(runs, name, change, message):
    """A row of another pool than the run's; a candidate, list or question twice, missing or out of its place; and rows
    that do not fit each other (results.check_run): a file with another number of rows than run.json recorded, a list of
    a paper or menu the run does not hold, a list naming a candidate outside its menu, a question that does not show
    every list of its menu once."""
    _edit_rows(runs[0], name, change)
    with pytest.raises(UpstreamError, match=message):
        load_run(run_ref(runs[0]))


def test_the_two_shards_read_as_one(answered, runs):
    got = load_shards("t", 2, "qwen3-32b", IDS)
    assert got["runs"] == [f"answer/{r.name}" for r in answered[1]] and got["ignored"] == []
    assert sorted(got["candidates"]) == sorted(got["lists"]) == sorted(got["questions"]) == IDS
    assert all(len(got["candidates"][pid]) == 4 and list(got["lists"][pid]) == [2, 4] for pid in IDS)
    asked = {pid: list(got["questions"][pid]) for pid in IDS}                  # p1's and p3's menu 2 is one list: not asked
    assert asked == {"p1": [4], "p2": [2, 4], "p3": [4], "p4": [2, 4], "p5": [2, 4], "p6": [2, 4]}
    assert got["candidates"]["p2"] == load_run(runs[1])["candidates"]["p2"]
    assert got["settings"]["menus"] == [2, 4] and "shard" not in got["settings"] and "n_papers" not in got["settings"]
    assert got["settings"]["papers_sha256"] == read_run_card(answered[1][0])["settings"]["papers_sha256"]


def test_a_missing_incomplete_or_doubled_shard_is_refused(runs):
    one, two = runs
    with pytest.raises(UpstreamError, match="shard 1 of 3 is missing: no run tagged t-s1of3"):
        load_shards("t", 3, "qwen3-32b", IDS)
    with pytest.raises(UpstreamError, match="shard 1 of 2 is missing"):
        load_shards("other", 2, "qwen3-32b", IDS)
    with pytest.raises(UpstreamError, match="shard 1 of 2 is missing"):
        load_shards("t", 2, "qwen3-8b", IDS)                                   # another model's runs are not these
    with pytest.raises(UpstreamError, match="shard 1 of 1 is missing: no run tagged t under"):
        load_shards("t", 1, "qwen3-32b", IDS)                                  # the shards are not the unsharded run
    later = two.parent / two.name.replace(two.name.split("_")[0], "2031-01-01")
    shutil.copytree(two, later)
    with pytest.raises(UpstreamError, match="shard 2 of 2 is present twice"):
        load_shards("t", 2, "qwen3-32b", IDS)
    _edit_card(later, lambda c: c.update(status="started"))                    # a cut job's folder beside the complete run
    got = load_shards("t", 2, "qwen3-32b", IDS)
    assert got["ignored"] == [run_ref(later)] and got["runs"][1] == run_ref(two)
    assert shard_runs("t", 2, "qwen3-32b") == ([one, two], [run_ref(later)])
    _edit_card(two, lambda c: c.update(status="started"))
    with pytest.raises(UpstreamError, match="shard 2 of 2 is incomplete"):
        load_shards("t", 2, "qwen3-32b", IDS)
    shutil.rmtree(two)
    shutil.rmtree(later)
    with pytest.raises(UpstreamError, match="shard 2 of 2 is missing"):
        load_shards("t", 2, "qwen3-32b", IDS)


def test_shards_with_other_settings_or_another_input_are_refused(runs):
    two = runs[1]
    _edit_card(two, lambda c: c["settings"].update(seed=12))
    with pytest.raises(UpstreamError, match="differ in their settings: \\['seed'\\]"):
        load_shards("t", 2, "qwen3-32b", IDS)
    _edit_card(two, lambda c: c["settings"].update(seed=11, n_orders=1))       # its rows hold 2 orders a menu: check_run
    with pytest.raises(UpstreamError, match="menu 2: 2 questions for 2 lists \\(1 expected"):
        load_shards("t", 2, "qwen3-32b", IDS)
    _edit_card(two, lambda c: c["settings"].update(n_orders=2, papers_sha256=["0" * 64]))
    with pytest.raises(UpstreamError, match="differ in their settings: \\['papers_sha256'\\]"):
        load_shards("t", 2, "qwen3-32b", IDS)
    _edit_card(two, lambda c: c["settings"].update(pool="starts"))             # the other pool is another run, never a shard
    with pytest.raises(UpstreamError, match="a row of pool 'ordinary' in a run of pool 'starts'"):
        load_shards("t", 2, "qwen3-32b", IDS)


def test_every_paper_of_the_input_once(runs):
    """Each shard must hold exactly its share of the input's papers (shard i: papers i-1, i-1+n, ...), so the union is
    every paper once: a shard holding another shard's papers, an input with one more paper and an input in another
    order are refused."""
    one, two = runs
    with pytest.raises(UpstreamError, match="holds 3 papers, not exactly the 4 of shard 1 of 2"):
        load_shards("t", 2, "qwen3-32b", [*IDS, "p7"])
    with pytest.raises(UpstreamError, match="not exactly the 3 of shard 1 of 2"):
        load_shards("t", 2, "qwen3-32b", ["p2", "p1", "p3", "p4", "p5", "p6"])
    with pytest.raises(UpstreamError, match="holds 3 papers, not exactly the 0 of shard 1 of 2"):
        load_shards("t", 2, "qwen3-32b", [])                                   # no expected paper is never a pass
    shutil.rmtree(two)
    shutil.copytree(one, two)                                                  # shard 2's folder holding shard 1's papers
    _edit_card(two, lambda c: c["settings"].update(shard={"k": 2, "n": 2}))
    with pytest.raises(UpstreamError, match="not exactly the 3 of shard 2 of 2"):
        load_shards("t", 2, "qwen3-32b", IDS)


def test_a_paper_without_its_full_pool_is_refused(runs):
    def without_last_of_p1(rows):
        rows.remove(next(r for r in rows if r["paper_id"] == "p1" and r["candidate"] == 3))

    _edit_rows(runs[0], "candidates", without_last_of_p1)
    with pytest.raises(UpstreamError, match="11 candidates rows, run.json recorded 12"):       # check_run sees it first
        load_shards("t", 2, "qwen3-32b", IDS)
    _edit_card(runs[0], lambda c: c["written"].update(candidates=11))          # a run that recorded the short pool
    with pytest.raises(UpstreamError, match="paper p1 has 3 candidates, not 4"):
        load_shards("t", 2, "qwen3-32b", IDS)
    _edit_rows(runs[0], "candidates", lambda rows: rows.clear())               # a file without a row
    with pytest.raises(UpstreamError, match="0 candidates rows, run.json recorded 11"):
        load_shards("t", 2, "qwen3-32b", IDS)


def test_the_unsharded_run_is_one_shard(inputs, answer_exp, tokenizer, tiny_model):
    from starts_choice.answer.pipeline import run_answer
    run = run_answer(answer_exp(), model=tiny_model, tokenizer=tokenizer)
    got = load_shards("t", 1, "qwen3-32b", IDS)
    assert got["runs"] == [run_ref(run)] and list(got["candidates"]) == IDS and got["settings"]["n_candidates"] == 4
    assert shard_runs("t", 1, "qwen3-32b") == ([run], [])
    with pytest.raises(UpstreamError, match="shard 1 of 2 is missing: no run tagged t-s1of2"):
        load_shards("t", 2, "qwen3-32b", IDS)


def test_the_input_readers_keep_the_gold_part(inputs):
    """The evaluate step reads the inputs through this module: one file of a named part, or a run's files in order."""
    tune, test = (inputs / "data" / "inputs" / f"papers_{part}.jsonl" for part in ("tune", "test"))
    rows = load_input(tune, "tune")
    assert [r["paper_id"] for r in rows] == IDS and rows[0]["gold"] == {"authors": ["Ann Lee", "Bo Park", "Cy Diaz", "Di Evans"]}
    assert load_input(tune) == load_inputs([tune]) == rows
    with pytest.raises(RunConfigError, match="is of part 'test'"):
        load_input(test, "tune")
    with pytest.raises(RunConfigError, match="paper p1 is in .*papers_tune.jsonl and in .*papers_test.jsonl"):
        load_inputs([tune, test])                                              # the two files hold the same six papers


def test_every_written_column_is_documented_in_the_run_s_readme(answered):
    """data.md: every column a step writes is explained. The rows of each file hold exactly the documented columns, and
    the run's README is ``run_readme`` of its card with a table row for each of them."""
    run = answered[1][1]
    readme = (run / "README.md").read_text()
    for name, columns in COLUMNS.items():
        rows = list(iter_jsonl_resume(run / f"{name}.jsonl"))
        assert rows and all(list(r) == list(columns) for r in rows), name
        assert f"`{name}.jsonl.gz`, one row per" in readme and all(f"| {c} | {columns[c]} |" in readme for c in columns)
    assert readme == run_readme(read_run_card(run)) and "shard: {'k': 2, 'n': 2}" in readme
    assert "- pool: ordinary, 4 candidates a paper, 8 tokens an answer; menus [2, 4]; prompt mc_choose_lists_v2.txt, " \
           "2 orders" in readme
    assert re.search(r"- inputs: starts_choice/data/inputs/papers_tune.jsonl \([0-9a-f]{8}\), "
                     r".*mc_choose_lists_v2.txt \([0-9a-f]{8}\)", readme)
    assert "status: complete; papers: 3" in readme


def test_every_column_is_in_the_step_readme_s_metrics_table():
    """data.md: every column a step writes is explained in the Metrics table of its README."""
    text = (FOLDER / "src" / "starts_choice" / "answer" / "README.md").read_text()
    metrics = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", text, re.S | re.M).group(1)
    documented = set(re.findall(r"`([a-z_]+)`", metrics))
    assert not (set(CANDIDATE_COLUMNS) | set(LIST_COLUMNS) | set(QUESTION_COLUMNS)) - documented
