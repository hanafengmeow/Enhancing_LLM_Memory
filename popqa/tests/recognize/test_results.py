"""results.py: ``load_scores(ref, n_shards)`` reads every shard of one recognize run (design 9) and refuses a missing
shard, a shard of other settings, a text held twice or not at all, and a missing record (an option of a pool without
its A row, a window without its B row: a failed inference is an incomplete run, never an abstention, design 6.2,
7.2); the README lists every column."""

import gzip
import json
import shutil

import pytest

pytest.importorskip("torch")

from shared_core.common.files import iter_jsonl_resume, stored_path               # noqa: E402
from shared_core.common.runs import UpstreamError, read_run_card, run_ref   # noqa: E402
from shared_core.common.shards import plain_name                                 # noqa: E402

from popqa.common.pool_candidates import popqa_texts                               # noqa: E402
from popqa.recognize.pipeline import run_recognize                               # noqa: E402
from popqa.recognize.results import (POOL_COLUMNS, POOLS_FILE, ROW_COLUMNS, ROWS_FILE, load_scores,   # noqa: E402
                                     run_readme)

from .conftest import POOLS, merge_row                                           # noqa: E402

OPTIONS = (["Paris", "Lyon"], [], ["Banjul"], ["a", "b", "c"], ["red", "blue"])


@pytest.fixture
def shards(write_chain, inputs, tiny_model, tokenizer):
    """``make(exp)``: the two shards of a --limit 5 run of ``exp`` over OPTIONS; returns (ref, [shard folders])."""
    texts = popqa_texts(5)
    write_chain(8, [merge_row(t["text_id"], o) for t, o in zip(texts, OPTIONS)])

    def make(exp):
        runs = [run_recognize(exp, "qwen3-32b", 8, limit=5, shard=(k, 2), model=tiny_model, tokenizer=tokenizer)
                for k in (1, 2)]
        return run_ref(runs[0].with_name(plain_name(runs[0].name))), runs
    return make


def edit_card(run, **fields):
    """Change a finished run's run.json by hand (write_run_card refuses a finished run, as it should)."""
    f = run / "run.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), **fields}), encoding="utf-8")


def rewrite(path, rows):
    """Replace a stored rows file (compressed or plain) with ``rows``, compressed."""
    f = stored_path(path)
    f.unlink()
    with gzip.open(str(path) + ".gz", "wt", encoding="utf-8") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)


@pytest.mark.parametrize("exp,method", [("recognize_binary_v1.yaml", "binary"),
                                        ("recognize_comparative_v1.yaml", "comparative")])
def test_both_shards_are_read_as_one_run(shards, exp, method):
    ref, _ = shards(exp)
    got = load_scores(ref, 2)
    texts = popqa_texts(5)
    assert [p["text_id"] for p in got["pools"]] == [t["text_id"] for t in texts]        # the run's text order
    assert got["settings"]["method"] == method and got["settings"]["pool"] == POOLS[8]
    assert len(got["runs"]) == 2
    rows = got["rows"]
    assert set(rows) == {t["text_id"] for t, o in zip(texts, OPTIONS) if o}
    if method == "binary":
        assert {t: [r["candidate_id"] for r in rs] for t, rs in rows.items()} == \
               {t["text_id"]: list(range(len(o))) for t, o in zip(texts, OPTIONS) if o}
    else:
        assert {t: [r["window"] for r in rs] for t, rs in rows.items()} == \
               {t["text_id"]: list(range(len(o))) for t, o in zip(texts, OPTIONS) if o}


def test_a_missing_shard_or_a_wrong_shard_count_is_refused(shards):
    ref, runs = shards("recognize_binary_v1.yaml")
    with pytest.raises(UpstreamError):
        load_scores(ref, 1)                                                # the run has 2 shards, not an unsharded run
    with pytest.raises(UpstreamError):
        load_scores(ref, 3)
    shutil.rmtree(runs[1])
    with pytest.raises(UpstreamError):
        load_scores(ref, 2)


def test_an_incomplete_shard_is_refused(shards):
    ref, runs = shards("recognize_binary_v1.yaml")
    edit_card(runs[1], status="started")
    with pytest.raises(UpstreamError):
        load_scores(ref, 2)


def test_shards_of_other_settings_are_refused(shards):
    ref, runs = shards("recognize_binary_v1.yaml")
    card = read_run_card(runs[1])
    edit_card(runs[1], settings={**card["settings"], "top_k": card["settings"]["top_k"] + 1})
    with pytest.raises(UpstreamError, match="differ"):
        load_scores(ref, 2)


def test_a_text_in_two_shards_is_refused(shards):
    ref, runs = shards("recognize_binary_v1.yaml")
    p1, p2 = (list(iter_jsonl_resume(r / POOLS_FILE)) for r in runs)
    rewrite(runs[1] / POOLS_FILE, p2 + p1[:1])
    with pytest.raises(UpstreamError):
        load_scores(ref, 2)


def test_a_text_of_the_run_with_no_pool_row_is_refused(shards):
    ref, runs = shards("recognize_binary_v1.yaml")
    p2 = list(iter_jsonl_resume(runs[1] / POOLS_FILE))
    rewrite(runs[1] / POOLS_FILE, p2[1:])
    with pytest.raises(UpstreamError):
        load_scores(ref, 2)


@pytest.mark.parametrize("exp,method", [("recognize_binary_v1.yaml", "binary"),
                                        ("recognize_comparative_v1.yaml", "comparative")])
def test_a_missing_or_duplicate_record_is_refused(shards, exp, method):
    ref, runs = shards(exp)
    f = runs[0] / ROWS_FILE[method]
    rows = list(iter_jsonl_resume(f))
    rewrite(f, rows[:-1])
    with pytest.raises(UpstreamError):
        load_scores(ref, 2)
    rewrite(f, rows + rows[:1])
    with pytest.raises(UpstreamError):
        load_scores(ref, 2)


def test_the_readme_lists_every_column():
    for method in ("binary", "comparative"):
        text = run_readme({"run_id": "r", "status": "complete", "settings": {"method": method},
                           "written": {"recognize": 1}})
        assert all(f"| {c} |" in text for c in ROW_COLUMNS[method])
        assert all(f"| {c} |" in text for c in POOL_COLUMNS)


def _rows_of_first_text(run, method):
    """The rows of the shard's first text with 2 options (Paris, Lyon), and all its rows."""
    rows = list(iter_jsonl_resume(run / ROWS_FILE[method]))
    tid = popqa_texts(5)[0]["text_id"]
    return [i for i, r in enumerate(rows) if r["question_id"] == tid], rows


@pytest.mark.parametrize("field", ["text", "candidate_id"])
def test_a_rows_must_match_their_pool_option(shards, field):
    """Each A row's option id and text must be its pool's option at that place: two rows exchanging their texts, or
    their ids, keep the ids and counts whole and are still refused."""
    ref, runs = shards("recognize_binary_v1.yaml")
    (i, j), rows = _rows_of_first_text(runs[0], "binary")
    rows[i][field], rows[j][field] = rows[j][field], rows[i][field]
    rewrite(runs[0] / ROWS_FILE["binary"], rows)
    with pytest.raises(UpstreamError):
        load_scores(ref, 2)


@pytest.mark.parametrize("fields", [("members", "shown"), ("shown",), ("members",)])
def test_b_rows_must_match_the_schedule_and_the_pool(shards, fields):
    """Each B row's members must be grouping.schedule(n, group_size, seed, text id, K)[window], and its shown texts
    the pool's at those members: a row carrying another window's members (or texts) is refused."""
    ref, runs = shards("recognize_comparative_v1.yaml")
    (i, j), rows = _rows_of_first_text(runs[0], "comparative")
    for f in fields:
        rows[i][f], rows[j][f] = rows[j][f], rows[i][f]
    rewrite(runs[0] / ROWS_FILE["comparative"], rows)
    with pytest.raises(UpstreamError):
        load_scores(ref, 2)


@pytest.mark.parametrize("exp,method", [("recognize_binary_v1.yaml", "binary"),
                                        ("recognize_comparative_v1.yaml", "comparative")])
def test_a_pools_file_that_is_not_the_merge_pool_is_refused_even_with_rows_to_match(shards, exp, method):
    """The pools file and the rows swap two options' texts consistently (ids and counts unchanged): the rows match the
    pools file, but the pools file no longer matches the merge run the settings bind, which is re-read and compared."""
    ref, runs = shards(exp)
    tid = popqa_texts(5)[0]["text_id"]
    pools = list(iter_jsonl_resume(runs[0] / POOLS_FILE))
    p = next(x for x in pools if x["text_id"] == tid)
    a, b = p["options"][0], p["options"][1]
    a["text"], b["text"], a["normal"], b["normal"] = b["text"], a["text"], b["normal"], a["normal"]
    rewrite(runs[0] / POOLS_FILE, pools)
    swap = {a["text"]: b["text"], b["text"]: a["text"]}
    rows = list(iter_jsonl_resume(runs[0] / ROWS_FILE[method]))
    for r in rows:
        if r["question_id"] == tid:
            if method == "binary":
                r["text"] = swap[r["text"]]
            else:
                r["shown"] = [swap[x] for x in r["shown"]]
    rewrite(runs[0] / ROWS_FILE[method], rows)
    with pytest.raises(UpstreamError):
        load_scores(ref, 2)
