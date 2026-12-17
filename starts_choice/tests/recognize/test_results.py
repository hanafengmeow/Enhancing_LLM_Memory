"""Reading a recognize run back (recognize/results.py, design section 9): ``load_scores(ref, n_shards)`` reads every
shard of a run as one (any date, exactly one complete run a shard; ``n_shards`` None: ``ref`` is one unsharded run),
refuses a missing, duplicate or incomplete shard, shards with other settings, and a paper held twice or not at all. It
gives the first shard's run card, the shard references, the paper rows, and one row per candidate of every paper:
{question_id (the paper), candidate_id, score, votes}; A: the stored L_yes - L_no, votes None; B: votes over the m
scheduled appearances (comparative.vote_scores) and the vote count. The select step reads scores only from here."""

import json
import math
import shutil

import pytest

from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import UpstreamError, run_ref
from shared_core.recognition import comparative

from starts_choice.recognize.pipeline import run_recognize
from starts_choice.recognize.results import BINARY_FILE, PAPERS_FILE, WINDOWS_FILE, load_scores

IDS = ["p1", "p2", "p3", "p4", "p5", "p6"]


def _plain(d):
    """The reference of a shard run without its shard suffix."""
    return run_ref(d).rsplit("-s", 1)[0]


@pytest.fixture
def shards(bound_exp, tiny_model, tokenizer):
    """``make(method, n=2)``: the n shard runs of the experiment ``method`` on the worked pool; their folders."""
    def make(method, n=2):
        exp, _ = bound_exp(method)
        return [run_recognize(exp, "qwen3-32b", 8, shard=(i, n), model=tiny_model, tokenizer=tokenizer) for i in range(1, n + 1)]
    return make


def test_the_shards_of_a_binary_run_read_as_one(shards, example):
    runs = shards("binary")
    got = load_scores(_plain(runs[0]), 2)
    assert got["runs"] == [run_ref(r) for r in runs]
    assert got["card"] == json.loads((runs[0] / "run.json").read_text())
    s = got["card"]["settings"]
    assert (s["model"], s["method"], s["k"]) == ("qwen3-32b", "binary", 8)
    assert s["pool_run"].startswith("people/") and len(s["papers_sha256"]) == 1
    assert sorted(got["papers"]) == IDS and got["papers"]["p4"]["empty_pool"]
    assert all(list(r) == ["question_id", "candidate_id", "score", "votes"] for r in got["rows"])
    assert [(r["question_id"], r["candidate_id"]) for r in got["rows"]] == \
        [(pid, i + 1) for pid in IDS for i in range(len(example.POOL.get(pid, [])))]      # paper order, no row for p4
    stored = {(r["paper_id"], r["candidate_id"]): r["score"] for d in runs for r in iter_jsonl_resume(d / BINARY_FILE)}
    assert all(math.isclose(r["score"], stored[(r["question_id"], r["candidate_id"])]) and r["votes"] is None
               for r in got["rows"])


def test_an_unsharded_run_reads_with_no_shard_count(bound_exp, tiny_model, tokenizer):
    exp, _ = bound_exp("binary")
    d = run_recognize(exp, "qwen3-32b", 8, model=tiny_model, tokenizer=tokenizer)
    got = load_scores(run_ref(d), None)
    assert got["runs"] == [run_ref(d)] and len(got["rows"]) == 20


def test_a_comparative_run_reads_as_vote_shares(bound_exp, example, tiny_model, tokenizer):
    """B: a candidate's score is its votes over its m appearances (comparative.vote_scores over the stored parse),
    invalid and abstaining windows in the denominator; every candidate of a non-empty pool has one."""
    exp, _ = bound_exp("comparative")
    d = run_recognize(exp, "qwen3-32b", 8, model=tiny_model, tokenizer=tokenizer)
    got = load_scores(run_ref(d), None)
    windows = list(iter_jsonl_resume(d / WINDOWS_FILE))
    rows = {(r["question_id"], r["candidate_id"]): r for r in got["rows"]}
    assert len(rows) == len(got["rows"]) == 20
    for pid in IDS:
        n = len(example.POOL.get(pid, []))
        mine = [{"window": r["window"], "members": r["members"], "status": r["status"], "picked": r["picked"]}
                for r in windows if r["paper_id"] == pid]
        ids = got["papers"][pid]["candidate_ids"]
        for v in (comparative.vote_scores(mine, n, min(n, 8)) if n else []):
            r = rows[(pid, ids[v["place"]])]
            assert (r["score"], r["votes"]) == (v["score"], v["votes"])


def test_a_missing_shard_is_refused(shards):
    runs = shards("binary")
    shutil.rmtree(runs[1])
    with pytest.raises(UpstreamError, match="shard 2 of 2"):
        load_scores(_plain(runs[0]), 2)


def test_a_duplicate_shard_is_refused(shards):
    """The same shard complete twice (another date) is not read: which copy counts would be a choice made after
    seeing them."""
    runs = shards("binary")
    date, rest = runs[0].name.split("_", 1)
    shutil.copytree(runs[0], runs[0].with_name(f"2000-01-01_{rest}"))
    with pytest.raises(UpstreamError, match="2 complete runs"):
        load_scores(_plain(runs[0]), 2)


def test_an_incomplete_shard_is_refused(shards):
    runs = shards("binary")
    card = json.loads((runs[1] / "run.json").read_text())
    (runs[1] / "run.json").write_text(json.dumps({**card, "status": "started"}))
    with pytest.raises(UpstreamError, match="shard 2 of 2"):
        load_scores(_plain(runs[0]), 2)


def test_shards_with_other_settings_are_refused(shards):
    runs = shards("binary")
    card = json.loads((runs[1] / "run.json").read_text())
    card["settings"]["batch_size"] = 99
    (runs[1] / "run.json").write_text(json.dumps(card))
    with pytest.raises(UpstreamError, match="differ"):
        load_scores(_plain(runs[0]), 2)


def test_a_paper_held_by_two_shards_or_by_none_is_refused(shards):
    """Shard 2's paper rows rewritten to hold p1 (shard 1's) instead of p2: p1 twice, p2 nowhere."""
    import gzip
    runs = shards("binary")
    f = runs[1] / f"{PAPERS_FILE}.gz"
    rows = [json.loads(line) for line in gzip.open(f, "rt", encoding="utf-8")]
    first = [json.loads(line) for line in gzip.open(runs[0] / f"{PAPERS_FILE}.gz", "rt", encoding="utf-8")]
    rows[0] = first[0]
    with gzip.open(f, "wt", encoding="utf-8") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)
    with pytest.raises(UpstreamError, match="p1|p2"):
        load_scores(_plain(runs[0]), 2)


def test_a_reference_of_another_step_is_refused(pool_run):
    with pytest.raises(UpstreamError, match="not a run of the recognize step"):
        load_scores(run_ref(pool_run()), None)


def _rewrite(file, change):
    """Rewrite a run's compressed rows file with ``change(rows)`` (a list changed in place)."""
    import gzip
    rows = [json.loads(line) for line in gzip.open(file, "rt", encoding="utf-8")]
    change(rows)
    with gzip.open(file, "wt", encoding="utf-8") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)


def _swap(rows, i, j, key):
    rows[i][key], rows[j][key] = rows[j][key], rows[i][key]


def test_binary_rows_whose_texts_do_not_fit_their_pool_places_are_refused(bound_exp, tiny_model, tokenizer):
    """p1's first two rows keep their ids, places and count, but their texts are swapped ("A. Lee" scored as
    "Ann Lee"): a stale or mixed row is refused, not read under the wrong name."""
    exp, _ = bound_exp("binary")
    d = run_recognize(exp, "qwen3-32b", 8, model=tiny_model, tokenizer=tokenizer)
    _rewrite(d / f"{BINARY_FILE}.gz", lambda rows: _swap(rows, 0, 1, "text"))
    with pytest.raises(UpstreamError, match="p1"):
        load_scores(run_ref(d), None)


def test_binary_rows_at_the_wrong_place_are_refused(bound_exp, tiny_model, tokenizer):
    exp, _ = bound_exp("binary")
    d = run_recognize(exp, "qwen3-32b", 8, model=tiny_model, tokenizer=tokenizer)
    _rewrite(d / f"{BINARY_FILE}.gz", lambda rows: _swap(rows, 0, 1, "place"))
    with pytest.raises(UpstreamError, match="p1"):
        load_scores(run_ref(d), None)


def test_a_papers_file_that_is_not_the_bound_pool_is_refused(bound_exp, tiny_model, tokenizer):
    """papers.jsonl and the rows agree with each other but not with the people run: p1's texts swapped in both."""
    exp, _ = bound_exp("binary")
    d = run_recognize(exp, "qwen3-32b", 8, model=tiny_model, tokenizer=tokenizer)

    def swap_texts(rows):
        rows[0]["texts"][0], rows[0]["texts"][1] = rows[0]["texts"][1], rows[0]["texts"][0]
    _rewrite(d / f"{PAPERS_FILE}.gz", swap_texts)
    _rewrite(d / f"{BINARY_FILE}.gz", lambda rows: _swap(rows, 0, 1, "text"))
    with pytest.raises(UpstreamError, match="p1"):
        load_scores(run_ref(d), None)


@pytest.mark.parametrize("key", ["members", "shown", "candidate_ids"])
def test_a_window_that_is_not_its_scheduled_window_is_refused(bound_exp, tiny_model, tokenizer, key):
    """p3's windows 0 and 1 trade their places, names or ids (counts and window numbers unchanged): refused."""
    exp, _ = bound_exp("comparative")
    d = run_recognize(exp, "qwen3-32b", 8, model=tiny_model, tokenizer=tokenizer)

    def swap(rows):
        i, j = [n for n, r in enumerate(rows) if r["paper_id"] == "p3"][:2]
        _swap(rows, i, j, key)
    _rewrite(d / f"{WINDOWS_FILE}.gz", swap)
    with pytest.raises(UpstreamError, match="p3"):
        load_scores(run_ref(d), None)


@pytest.mark.parametrize("method", ["binary", "comparative"])
def test_a_shard_of_empty_pools_only_reads_back(bound_exp, example, method, tiny_model, tokenizer):
    """With pools for p1, p3 and p5 only, shard 2 of 2 (p2, p4, p6) holds confirmed empty pools only: it asks
    nothing, still writes its (empty) rows file, and the two shards read back as one."""
    pool = {pid: example.POOL[pid] for pid in ("p1", "p3", "p5")}
    exp, _ = bound_exp(method, run_kwargs={"pool": pool})
    runs = [run_recognize(exp, "qwen3-32b", 8, shard=(i, 2), model=tiny_model, tokenizer=tokenizer) for i in (1, 2)]
    name = BINARY_FILE if method == "binary" else WINDOWS_FILE
    assert (runs[1] / f"{name}.gz").exists() and not list(iter_jsonl_resume(runs[1] / name))
    got = load_scores(_plain(runs[0]), 2)
    assert [pid for pid, p in got["papers"].items() if p["empty_pool"]] == ["p2", "p4", "p6"]
    assert {r["question_id"] for r in got["rows"]} == {"p1", "p3", "p5"}


def test_a_shard_with_candidates_but_no_rows_file_is_refused(shards):
    runs = shards("binary")
    (runs[0] / f"{BINARY_FILE}.gz").unlink()
    with pytest.raises(UpstreamError, match="no binary.jsonl"):
        load_scores(_plain(runs[0]), 2)
