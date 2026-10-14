"""Co-authors from Semantic Scholar without a key (elm.authorship.distractors.coauthors_s2): canned JSON
through the ``polite_session`` fixture (tests/conftest.py), so nothing touches the network or sleeps."""

import json

from elm.authorship.distractors import coauthors_s2 as s2
from elm.authorship.distractors.coauthors_s2 import (
    API, BATCH_SIZE, LOG_FILE, SUMMARY_KEYS, author_cache_file, coauthors_of, fetch_all, fetch_author_papers,
    first_author, first_author_ids, paper_cache_file, read_paper_ids, run, summary_row, write_summary,
)


def author(aid, name):
    return {"authorId": aid, "name": name}


def batch_answers(method, url, params, body):
    """One batch entry per id: p<k> has first author id <k>; 'missing' is unknown; 'noid' has no author id."""
    out = []
    for pid in body["ids"]:
        if pid == "missing":
            out.append(None)
        elif pid == "noid":
            out.append({"paperId": pid, "authors": [author(None, "Nobody")]})
        else:
            k = pid[1:]
            out.append({"paperId": pid, "authors": [author(k, f"Ann {k}"), author("z", "Zed Co")]})
    return 200, out


def refuse(method, url, params, body):
    return 429, None


# ── step 1: first authors ────────────────────────────────────────────────────

def test_first_author_extraction():
    assert first_author({"authors": [author("7", "Ann Lee"), author("8", "Bo")]}) == {"author_id": "7", "name": "Ann Lee", "position": 0}
    assert first_author(None) is None
    assert first_author({"authors": []}) is None
    assert first_author({"authors": [author(None, "Nobody")]}) is None


def test_batches_of_500_and_one_cache_file_per_paper(tmp_dir, polite_session):
    ids = [f"p{i}" for i in range(1203)] + ["missing", "noid"]
    s = polite_session(batch_answers)
    firsts = first_author_ids(ids, s, tmp_dir)
    sizes = [len(call[3]["ids"]) for call in s.http.calls]
    assert sizes == [500, 500, 205] and all(call[1] == f"{API}/paper/batch" for call in s.http.calls)
    assert all(n <= BATCH_SIZE for n in sizes) and all(call[2] == {"fields": "authors"} for call in s.http.calls)
    assert len(firsts) == 1205
    assert firsts["p0"] == {"author_id": "0", "name": "Ann 0", "position": 0}
    assert firsts["missing"] is None and firsts["noid"] is None
    assert paper_cache_file(tmp_dir, "p1202").exists() and paper_cache_file(tmp_dir, "missing").exists()
    assert json.loads(paper_cache_file(tmp_dir, "missing").read_text())["paper"] is None


def test_first_authors_resume_from_cache_without_a_request(tmp_dir, polite_session):
    first_author_ids(["p1", "p2"], polite_session(batch_answers), tmp_dir)
    s = polite_session(refuse)                                # would fail if anything were asked
    assert first_author_ids(["p1", "p2"], s, tmp_dir)["p2"]["author_id"] == "2"
    assert s.http.calls == []
    s = polite_session(batch_answers)                         # a new paper is asked, the cached ones are not
    first_author_ids(["p1", "p2", "p3"], s, tmp_dir)
    assert [call[3]["ids"] for call in s.http.calls] == [["p3"]]


def test_failed_batch_leaves_no_cache_and_is_left_out(tmp_dir, polite_session):
    s = polite_session(refuse, max_retries=0)
    assert first_author_ids(["p1"], s, tmp_dir) == {}
    assert not paper_cache_file(tmp_dir, "p1").exists() and s.n_failed == 1


# ── step 2: author papers (paging, cache) and the co-author counting ─────────

PAGE1 = [{"paperId": "x1", "title": "T1", "year": 2001, "authors": [author("1", "Ann Lee"), author("2", "Bo Chen"), author("3", "Cy Dow")]},
         {"paperId": "x2", "title": "T2", "year": 2002, "authors": [author("2", "Bo Chen"), author("1", "Ann Lee"), author("2", "Bo Chen")]}]
PAGE2 = [{"paperId": "x3", "title": "T3", "year": 2003, "authors": [author("1", "Ann Lee"), author("4", "Al Ash"), author(None, "No Id")]}]


def two_pages(method, url, params, body):
    assert url == f"{API}/author/1/papers" and params["limit"] == 1000 and params["fields"] == "authors,title,year"
    return (200, {"offset": 0, "next": 1000, "data": PAGE1}) if params["offset"] == 0 else (200, {"offset": 1000, "data": PAGE2})


def test_author_papers_follow_next_and_are_cached_once(tmp_dir, polite_session):
    s = polite_session(two_pages)
    record = fetch_author_papers("1", s, tmp_dir)
    assert [call[2]["offset"] for call in s.http.calls] == [0, 1000]
    assert record["n_papers"] == 3 and record["found"] and not record["truncated"]
    assert [p["paperId"] for p in record["papers"]] == ["x1", "x2", "x3"]
    assert json.loads(author_cache_file(tmp_dir, "1").read_text())["n_papers"] == 3
    s = polite_session(refuse)
    assert fetch_author_papers("1", s, tmp_dir)["n_papers"] == 3 and s.http.calls == []   # from the cache


def test_failed_author_call_leaves_no_cache(tmp_dir, polite_session):
    s = polite_session(refuse, max_retries=1)
    assert fetch_author_papers("2", s, tmp_dir) is None
    assert not author_cache_file(tmp_dir, "2").exists() and s.n_failed == 1 and s.clock.sleeps == [2.0]


def test_unknown_author_is_cached_as_not_found(tmp_dir, polite_session):
    record = fetch_author_papers("404", polite_session(lambda *a: (404, {"error": "not found"})), tmp_dir)
    assert record["found"] is False and record["n_papers"] == 0 and author_cache_file(tmp_dir, "404").exists()


def test_coauthors_of_counts_once_per_paper_and_orders():
    out = coauthors_of("1", PAGE1 + PAGE2)
    assert out == [{"author_id": "2", "name": "Bo Chen", "n_shared_papers": 2},       # twice in x2 counts once
                   {"author_id": "4", "name": "Al Ash", "n_shared_papers": 1},        # ties: by name
                   {"author_id": "3", "name": "Cy Dow", "n_shared_papers": 1}]        # no id: skipped
    assert coauthors_of("1", []) == []


# ── the loop, the summary, the whole job ─────────────────────────────────────

def both_steps(method, url, params, body):
    """Step 1: the batch; step 2: one page of papers for any author."""
    return batch_answers(method, url, params, body) if method == "POST" else (200, {"data": PAGE1})


def test_fetch_all_stops_when_the_pool_refuses(tmp_dir, polite_session):
    ids = [f"p{i}" for i in range(501)]                       # two batches, both refused -> the loop stops
    stats = fetch_all(ids, polite_session(refuse, max_retries=0, max_fail_streak=2), tmp_dir, log=lambda line: None)
    assert stats["stopped"] and stats["papers_done"] == 0 and stats["failed_calls"] == 2 and stats["calls"] == 2
    assert not any(paper_cache_file(tmp_dir, i).exists() for i in ids)


def test_fetch_all_then_summary_rows(tmp_dir, polite_session, monkeypatch):
    monkeypatch.setattr(s2, "utc_now", lambda: "2026-10-14T00:00:00+00:00")
    ids, lines = ["p1", "missing"], []
    stats = fetch_all(ids, polite_session(both_steps), tmp_dir, log=lines.append)
    assert (stats["papers_done"], stats["authors"], stats["authors_fetched"], stats["failed_calls"]) == (2, 1, 1, 0)
    assert any("to fetch: 1" in line for line in lines)

    out = tmp_dir / "coauthors.jsonl"
    rows = write_summary(ids + ["pending"], tmp_dir, out)
    assert [r["paper_id"] for r in rows] == ["p1", "missing"]           # 'pending' was never asked
    assert tuple(rows[0]) == SUMMARY_KEYS
    assert rows[0]["first_author_id"] == "1" and rows[0]["first_author_name"] == "Ann 1"
    assert rows[0]["n_author_papers"] == 2 and rows[0]["fetched_at"] == "2026-10-14T00:00:00+00:00"
    assert rows[0]["coauthors"][0] == {"author_id": "2", "name": "Bo Chen", "n_shared_papers": 2}
    assert rows[1] == {"paper_id": "missing", "first_author_id": None, "first_author_name": None,
                       "n_author_papers": None, "coauthors": [], "fetched_at": "2026-10-14T00:00:00+00:00"}
    assert [json.loads(line)["paper_id"] for line in out.read_text().splitlines()] == ["p1", "missing"]

    s = polite_session(refuse)                                # running again asks nothing: all cached
    assert fetch_all(ids, s, tmp_dir, log=lambda line: None)["authors_fetched"] == 0 and s.http.calls == []


def test_summary_row_format():
    record = {"n_papers": 1, "papers": PAGE2, "fetched_at": "t1"}
    row = summary_row("p", {"author_id": "1", "name": "Ann Lee", "position": 0}, record, "t0")
    assert tuple(row) == SUMMARY_KEYS and row["fetched_at"] == "t1"
    assert row["coauthors"] == [{"author_id": "4", "name": "Al Ash", "n_shared_papers": 1}]
    assert summary_row("p", None, None, "t0")["fetched_at"] == "t0"


def test_run_reads_the_csv_writes_summary_and_log(tmp_dir, polite_session, capsys):
    papers_csv = tmp_dir / "papers.csv"
    papers_csv.write_text("paper_id,title,year\np1,T,2001\np2,U,2002\nmissing,V,2003\n", encoding="utf-8")
    assert read_paper_ids(papers_csv) == ["p1", "p2", "missing"]
    cache, summary = tmp_dir / "cache", tmp_dir / "out" / "coauthors.jsonl"
    s = polite_session(both_steps)
    stats = run(papers_csv, cache, summary, limit=2, interval=0.0, session=s)      # only p1 and p2 are fetched
    assert (stats["papers"], stats["papers_done"], stats["authors_fetched"]) == (2, 2, 2)
    assert [json.loads(line)["paper_id"] for line in summary.read_text().splitlines()] == ["p1", "p2"]
    log = (summary.parent / LOG_FILE).read_text()
    assert "start: 2 of 3 papers" in log and "done: papers answered 2 of 2" in log
    out = capsys.readouterr().out
    assert "example: Ann 1: 2 papers, 2 co-authors" in out and "co-authors per first author over 2 rows" in out
    assert [call[3]["ids"] for call in s.http.calls if call[0] == "POST"] == [["p1", "p2"]]
