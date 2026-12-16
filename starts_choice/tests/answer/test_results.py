"""How an answer run is read back: the names, one run's candidates by paper, a set of shard runs read as one and every
way they can fail to fit, the input readers, and the columns' documentation. The runs are the ``answered`` fixture's:
the ordinary pool of the six made-up papers, 4 candidates a paper, in 2 shards (p1, p3, p5 and p2, p4, p6)."""

import gzip
import json
import re
import shutil
from pathlib import Path

import pytest

from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError, UpstreamError, read_run_card, run_ref

from starts_choice.answer import results
from starts_choice.answer.results import (CANDIDATE_COLUMNS, load_input, load_inputs, load_run, load_shards, run_readme, shard_runs)

FOLDER = Path(__file__).resolve().parents[2]                 # starts_choice/
IDS = ["p1", "p2", "p3", "p4", "p5", "p6"]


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
    assert results.ARMS == ("ordinary", "starts") and results.STEP == "answer" and results.CANDIDATES_FILE == "candidates.jsonl"


def test_load_run_gives_the_candidates_by_paper(runs):
    """Shard 1 of 2: papers p1, p3, p5, each with its 4 stored samples as candidates, in order."""
    run = load_run(run_ref(runs[0]))
    assert sorted(run["candidates"]) == ["p1", "p3", "p5"] and set(run) == {"card", "candidates"}
    assert run["card"]["settings"]["shard"] == {"k": 1, "n": 2} and run["card"]["settings"]["pool"] == "ordinary"
    cands = run["candidates"]["p1"]
    assert [(c["candidate"], c["sample_index"], c["text"]) for c in cands] == \
        [(0, 0, "Ann Lee; Bo Park"), (1, 1, "A. Lee; B. Park"), (2, 2, "Quin Wrong"), (3, 3, "Ann Lee")]
    assert all(set(c) == set(CANDIDATE_COLUMNS) and c["pool"] == "ordinary" and c["start"] is None for c in cands)


def test_load_run_refuses_what_is_not_a_complete_answer_run(runs):
    with pytest.raises(UpstreamError, match="not a run of the answer step"):
        load_run("evaluate/x")
    with pytest.raises(UpstreamError, match="no complete answer run"):
        load_run("answer/2000-01-01_qwen3-32b_nothing")
    _edit_card(runs[0], lambda c: c.update(status="started"))
    with pytest.raises(UpstreamError, match="no complete answer run there \\(run.json status 'started'\\)"):
        load_run(run_ref(runs[0]))


def test_load_run_refuses_a_run_with_its_file_missing(runs):
    """The row file is not in git: a complete run whose file was not fetched is refused, with the command to fetch."""
    (runs[0] / "candidates.jsonl.gz").unlink()
    with pytest.raises(UpstreamError, match="has no candidates.jsonl.gz here; fetch it: .*fetch.py --experiment starts_choice"):
        load_run(run_ref(runs[0]))


def _swap(rows):
    rows[1], rows[2] = rows[2], rows[1]


@pytest.mark.parametrize("change, message", [
    (lambda rows: rows[0].update(pool="starts"), "a row of pool 'starts' in a run of pool 'ordinary'"),
    (_swap, "candidate 2 of paper p1 is out of order in candidates.jsonl"),
    (lambda rows: rows.pop(1), "candidate 2 of paper p1 is out of order in candidates.jsonl"),      # one missing
    (lambda rows: rows.append(dict(rows[0])), "candidate 0 of paper p1 is out of order"),           # one twice
    (lambda rows: rows.pop(0), "candidate 1 of paper p1 is out of order"),                          # the first missing
    (lambda rows: rows.pop(), "11 candidates rows, run.json recorded 12"),                          # the last missing
    (lambda rows: rows.clear(), "0 candidates rows, run.json recorded 12")])                        # an emptied file
def test_load_run_refuses_rows_that_do_not_fit(runs, change, message):
    """A row of another pool than the run's; a candidate twice, missing or out of its place; another number of rows than
    run.json recorded."""
    _edit_rows(runs[0], "candidates", change)
    with pytest.raises(UpstreamError, match=message):
        load_run(run_ref(runs[0]))


def test_the_two_shards_read_as_one(answered, runs):
    got = load_shards("t", 2, "qwen3-32b", IDS)
    assert got["runs"] == [f"answer/{r.name}" for r in answered[1]] and got["ignored"] == []
    assert sorted(got["candidates"]) == IDS and all(len(got["candidates"][pid]) == 4 for pid in IDS)
    assert got["candidates"]["p2"] == load_run(runs[1])["candidates"]["p2"]
    assert got["settings"]["n_candidates"] == 4 and "shard" not in got["settings"] and "n_papers" not in got["settings"]
    assert got["settings"]["papers_sha256"] == read_run_card(answered[1][0])["settings"]["papers_sha256"]


def test_a_missing_or_incomplete_shard_is_refused_and_a_doubled_one_reads_its_earlier_run(runs):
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
    got = load_shards("t", 2, "qwen3-32b", IDS)                                  # the same shard complete twice: the earlier is read
    assert got["runs"][1] == run_ref(two) and got["ignored"] == [run_ref(later)]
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
    _edit_card(two, lambda c: c["settings"].update(max_new_tokens=9))
    with pytest.raises(UpstreamError, match="differ in their settings: \\['max_new_tokens'\\]"):
        load_shards("t", 2, "qwen3-32b", IDS)
    _edit_card(two, lambda c: c["settings"].update(max_new_tokens=8, papers_sha256=["0" * 64]))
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
    with pytest.raises(UpstreamError, match="11 candidates rows, run.json recorded 12"):       # load_run sees it first
        load_shards("t", 2, "qwen3-32b", IDS)
    _edit_card(runs[0], lambda c: c["written"].update(candidates=11))          # a run that recorded the short pool
    with pytest.raises(UpstreamError, match="paper p1 has 3 candidates, not 4"):
        load_shards("t", 2, "qwen3-32b", IDS)
    _edit_rows(runs[0], "candidates", lambda rows: rows.clear())               # a file without a row
    with pytest.raises(UpstreamError, match="0 candidates rows, run.json recorded 11"):
        load_shards("t", 2, "qwen3-32b", IDS)


def _as_starts(runs, rank_of=lambda pid: 1) -> None:
    """The ``answered`` runs rewritten as runs of the starts pool: every candidate gets a forced start, candidate 0 of a
    paper with the rank ``rank_of(paper)`` (None: no start), the others ranks 2, 3, ..."""
    def starts(rows):
        for r in rows:
            rank = rank_of(r["paper_id"]) if r["candidate"] == 0 else r["candidate"] + 1
            r.update(pool="starts", sample_index=None,
                     start=None if rank is None else {"token_id": 7, "text": r["text"][:2], "logp": -1.0, "rank": rank})
    for d in runs:
        _edit_rows(d, "candidates", starts)
        _edit_card(d, lambda c: c["settings"].update(pool="starts"))


def test_load_greedy_gives_candidate_0_of_the_starts_pool(runs):
    """Candidate 0 of the starts pool, whose start has rank 1, is the model's greedy answer: its text and finish
    reason, for every paper in the input's order."""
    _as_starts(runs)
    got = results.load_greedy("t", 2, "qwen3-32b", IDS)
    assert got["runs"] == [run_ref(d) for d in runs] and got["settings"]["pool"] == "starts"
    assert list(got["greedy"]) == IDS
    assert got["greedy"]["p1"] == {"text": "Ann Lee; Bo Park", "finish_reason": "stop"}
    assert got["greedy"]["p6"] == {"text": "Lou Reed", "finish_reason": "stop"}
    assert results.has_stored_greedy("qwen3-32b") and not results.has_stored_greedy("qwen2.5-72b")


def test_load_greedy_refuses_what_is_not_the_greedy_answer(runs):
    """The ordinary pool (candidate 0 is a stored sample); a candidate 0 whose start is not the most likely token
    (rank 2), or that has no start (load_shards refuses a paper without every candidate in its place)."""
    with pytest.raises(UpstreamError, match="hold the ordinary pool: only the starts pool's candidate 0 is the greedy answer"):
        results.load_greedy("t", 2, "qwen3-32b", IDS)
    _as_starts(runs, lambda pid: {"p3": 2, "p4": 2}.get(pid, 1))
    with pytest.raises(UpstreamError, match="2 paper\\(s\\) whose candidate 0 has a start of rank other than 1, .*the first: p3, rank 2"):
        results.load_greedy("t", 2, "qwen3-32b", IDS)
    _as_starts(runs, lambda pid: None if pid == "p2" else 1)
    with pytest.raises(UpstreamError, match="1 paper\\(s\\) whose candidate 0 .*the first: p2, rank None"):
        results.load_greedy("t", 2, "qwen3-32b", IDS)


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
    """data.md: every column a step writes is explained. The rows hold exactly the documented columns, and the run's
    README is ``run_readme`` of its card with a table row for each of them."""
    run = answered[1][1]
    readme = (run / "README.md").read_text()
    rows = list(iter_jsonl_resume(run / "candidates.jsonl"))
    assert rows and all(list(r) == list(CANDIDATE_COLUMNS) for r in rows)
    assert "`candidates.jsonl.gz`, one row per" in readme
    assert all(f"| {c} | {CANDIDATE_COLUMNS[c]} |" in readme for c in CANDIDATE_COLUMNS)
    assert readme == run_readme(read_run_card(run)) and "shard: {'k': 2, 'n': 2}" in readme
    assert "- pool: ordinary, 4 candidates a paper, 8 tokens an answer" in readme
    assert re.search(r"- inputs: starts_choice/data/inputs/papers_tune.jsonl \([0-9a-f]{8}\)", readme)
    assert "status: complete; papers: 3" in readme


def test_every_column_is_in_the_step_readme_s_metrics_table():
    """data.md: every column a step writes is explained in the Metrics table of its README."""
    text = (FOLDER / "src" / "starts_choice" / "answer" / "README.md").read_text()
    metrics = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", text, re.S | re.M).group(1)
    documented = set(re.findall(r"`([a-z_]+)`", metrics))
    assert not set(CANDIDATE_COLUMNS) - documented


def test_a_reader_of_the_greedy_answer_keeps_candidate_0_s_columns_only(runs):
    """``columns`` and ``first`` cut a row down once it is checked: the named columns of the first candidates, an empty
    row for every later one (still counted in its place), so no reader holds the token lists of a whole run; the
    refusals stay (a candidate out of its place)."""
    _as_starts(runs)
    got = load_shards("t", 2, "qwen3-32b", IDS, columns=("text", "finish_reason"), first=1)
    assert got["candidates"]["p1"] == [{"text": "Ann Lee; Bo Park", "finish_reason": "stop"}, {}, {}, {}]
    assert load_shards("t", 2, "qwen3-32b", IDS, columns=("candidate",))["candidates"]["p2"] == [{"candidate": i} for i in range(4)]
    assert "token_ids" in load_shards("t", 2, "qwen3-32b", IDS)["candidates"]["p1"][3]      # without them: the row as stored
    _edit_rows(runs[0], "candidates", lambda rows: rows[2].update(candidate=7))
    with pytest.raises(UpstreamError, match="candidate 7 of paper p1 is out of order"):
        load_shards("t", 2, "qwen3-32b", IDS, columns=("text",), first=1)
