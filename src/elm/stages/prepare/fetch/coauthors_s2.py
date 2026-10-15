"""The co-authors of every first author from Semantic Scholar WITHOUT an API key (no key is read, looked
for or sent), for the coauthor kind of the multiple choice. Two endpoints of the keyless pool (verified
2026-10-14; keyless search is refused, but our ``paper_id`` IS a Semantic Scholar id, so none is needed):

* ``POST /graph/v1/paper/batch?fields=authors`` with ``{"ids": [...]}``, at most 500 ids per call:
  each paper's authors (``authorId``, ``name``) in the order of the ids, ``null`` for an unknown id.
* ``GET /graph/v1/author/{id}/papers?fields=authors,title,year&limit=1000``: the author's papers with
  their authors; ``next`` in the answer is the offset of the next page.

Every answer is cached as one JSON file per paper (``<cache>/papers/<paper_id>.json``) and per author
(``<cache>/authors/<author_id>.json``), so a fetch can stop and continue at any time: a failed call
leaves no file and is asked again next time. The co-authors of an author are the union of the other
authors over all of the author's papers, with the number of shared papers.

This module needs only the standard library and ``requests`` (no pandas, no yaml): ``run`` is the whole
job and is what scripts/prepare/fetch_coauthors.py calls. The full fetch runs on another machine (user,
2026-10-14): clone the repo, ``pip install requests``, ``PYTHONPATH=src``, give ``--cache-dir`` and
``--summary``; it is resumable (run the same command again). The commands are in the script's ``--help``.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from ....common.files import write_json_atomic, write_jsonl
from ....common.polite_http import ApiRefused, Session

API = "https://api.semanticscholar.org/graph/v1"
BATCH_SIZE = 500                      # the paper batch endpoint takes at most 500 ids per call
PAGE_SIZE = 1000                      # the author papers endpoint returns at most 1000 papers per call
MAX_OFFSET = 10_000                   # paging stops here (the endpoint refuses offsets beyond it)
AUTHOR_FIELDS = "authors,title,year"

CACHE_DIR_NAME = "coauthors_cache"    # under data/prepared/ on the laptop
PAPERS_SUBDIR, AUTHORS_SUBDIR = "papers", "authors"
SUMMARY_FILE = "coauthors.jsonl"      # under data/prepared/ on the laptop
LOG_FILE = "coauthors_fetch.log"      # next to the summary, appended
SUMMARY_KEYS = ("paper_id", "first_author_id", "first_author_name", "n_author_papers", "coauthors", "fetched_at")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def paper_cache_file(cache_dir: Path, paper_id: str) -> Path:
    return cache_dir / PAPERS_SUBDIR / f"{paper_id}.json"


def author_cache_file(cache_dir: Path, author_id: str) -> Path:
    return cache_dir / AUTHORS_SUBDIR / f"{author_id}.json"


def _read(file: Path) -> dict | None:
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None


def read_paper_ids(papers_file: Path) -> list[str]:
    """The ``paper_id`` column of papers_9108.csv (any CSV with that column), in file order; no pandas."""
    with open(papers_file, encoding="utf-8", newline="") as f:
        return [row["paper_id"] for row in csv.DictReader(f)]


# ── step 1: the first author of every paper ──────────────────────────────────

def first_author(paper: dict | None) -> dict | None:
    """``{"author_id", "name", "position": 0}`` from a batch entry; None when the paper is unknown
    (``null``), has no authors, or its first author has no id."""
    authors = (paper or {}).get("authors") or []
    if not authors or not (authors[0] or {}).get("authorId"):
        return None
    return {"author_id": str(authors[0]["authorId"]), "name": authors[0].get("name"), "position": 0}


def first_author_ids(paper_ids: list[str], session: Session, cache_dir: Path,
                     log: Callable[[str], None] | None = None) -> dict[str, dict | None]:
    """The first author of every paper from the batch endpoint, ``BATCH_SIZE`` ids per call, every
    answer cached as papers/<paper_id>.json (a paper already cached is not asked again). Returns
    ``{paper_id: first_author(...)}``; a paper whose batch call failed is left out (asked next time)."""
    (cache_dir / PAPERS_SUBDIR).mkdir(parents=True, exist_ok=True)
    todo = [i for i in paper_ids if not paper_cache_file(cache_dir, i).exists()]
    chunks = [todo[i:i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    for k, chunk in enumerate(chunks, 1):
        reply = session.post(f"{API}/paper/batch", params={"fields": "authors"}, json={"ids": chunk})
        if reply.status != 200 or not isinstance(reply.data, list) or len(reply.data) != len(chunk):
            if log:
                log(f"  batch {k}/{len(chunks)}: FAILED (status {reply.status}); its {len(chunk)} papers are asked next time")
            continue
        now = utc_now()
        for pid, entry in zip(chunk, reply.data):
            write_json_atomic(paper_cache_file(cache_dir, pid), {"paper_id": pid, "paper": entry, "fetched_at": now})
        if log:
            log(f"  batch {k}/{len(chunks)}: {len(chunk)} papers, {sum(1 for e in reply.data if first_author(e))} with a first author id")
    out = {}
    for pid in paper_ids:
        cached = _read(paper_cache_file(cache_dir, pid))
        if cached is not None:
            out[pid] = first_author(cached["paper"])
    return out


# ── step 2: the papers of one author ─────────────────────────────────────────

def fetch_author_papers(author_id: str, session: Session, cache_dir: Path) -> dict | None:
    """The author's papers with their authors, all pages, cached as authors/<author_id>.json
    (``author_id, found, n_papers, truncated, papers, fetched_at``); the cache is returned when it
    exists. None when a call failed: nothing is cached and the author is asked again next time."""
    file = author_cache_file(cache_dir, author_id)
    cached = _read(file)
    if cached is not None:
        return cached
    papers, offset, found, truncated = [], 0, True, False
    while True:
        reply = session.get(f"{API}/author/{author_id}/papers",
                            params={"fields": AUTHOR_FIELDS, "limit": PAGE_SIZE, "offset": offset})
        if reply.status == 404:
            found = False
            break
        if reply.status != 200 or not isinstance(reply.data, dict):
            return None
        papers.extend(reply.data.get("data") or [])
        offset = reply.data.get("next")
        if offset is None:
            break
        if offset >= MAX_OFFSET:
            truncated = True
            break
    record = {"author_id": author_id, "found": found, "n_papers": len(papers), "truncated": truncated,
              "papers": papers, "fetched_at": utc_now()}
    file.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(file, record)
    return record


def coauthors_of(author_id: str, author_papers: list[dict]) -> list[dict]:
    """The other authors over the author's papers as ``{"author_id", "name", "n_shared_papers"}``, most
    shared papers first, then by name. An author id counts once per paper; authors without an id are
    skipped (they cannot be told apart); the name is the first one seen for that id."""
    counts: Counter = Counter()
    names: dict[str, str] = {}
    for paper in author_papers:
        seen = set()
        for a in paper.get("authors") or []:
            aid = (a or {}).get("authorId")
            if not aid or str(aid) == str(author_id) or aid in seen:
                continue
            seen.add(aid)
            counts[str(aid)] += 1
            names.setdefault(str(aid), a.get("name") or "")
    out = [{"author_id": aid, "name": names[aid], "n_shared_papers": n} for aid, n in counts.items()]
    return sorted(out, key=lambda c: (-c["n_shared_papers"], c["name"], c["author_id"]))


# ── the fetch loop, the summary, the whole job ───────────────────────────────

def fetch_all(paper_ids: list[str], session: Session, cache_dir: Path, log: Callable[[str], None] = print) -> dict:
    """Step 1 (first authors, batched) then step 2 (one author at a time, those not cached). Stops cleanly
    when the pool refuses us (``ApiRefused``) or on Ctrl-C. Returns the counts: papers, papers_done,
    authors, authors_cached_before, authors_fetched, failed_calls, calls, retries, seconds, stopped."""
    t0 = time.time()
    stats = {"papers": len(paper_ids), "papers_done": 0, "authors": 0, "authors_cached_before": 0,
             "authors_fetched": 0, "stopped": None}
    try:
        firsts = first_author_ids(paper_ids, session, cache_dir, log)
        stats["papers_done"] = len(firsts)
        author_ids = list(dict.fromkeys(f["author_id"] for f in firsts.values() if f))   # once each, paper order
        todo = [a for a in author_ids if not author_cache_file(cache_dir, a).exists()]
        stats["authors"], stats["authors_cached_before"] = len(author_ids), len(author_ids) - len(todo)
        log(f"papers: {len(paper_ids)} | answered: {len(firsts)} | with a first author id: {sum(1 for f in firsts.values() if f)} "
            f"| distinct first authors: {len(author_ids)} | cached before: {stats['authors_cached_before']} | to fetch: {len(todo)}")
        for i, aid in enumerate(todo, 1):
            if fetch_author_papers(aid, session, cache_dir) is not None:
                stats["authors_fetched"] += 1
            if i % 50 == 0 or i == len(todo):
                rate = (time.time() - t0) / i
                log(f"  {i}/{len(todo)} authors | fetched {stats['authors_fetched']} | failed calls {session.n_failed} "
                    f"| {rate:.1f} s per author | about {rate * (len(todo) - i) / 3600:.1f} h left")
    except ApiRefused as e:
        stats["stopped"] = str(e)
        log(f"stopping: {e}. Wait a while and run the same command again; nothing is lost.")
    except KeyboardInterrupt:
        stats["stopped"] = "interrupted"
        log("interrupted: the cache is kept; run the same command again to continue")
    stats.update(failed_calls=session.n_failed, calls=session.n_calls, retries=session.n_retries,
                 seconds=round(time.time() - t0, 1))
    return stats


def summary_row(paper_id: str, first: dict | None, record: dict | None, fetched_at: str) -> dict:
    """One row of coauthors.jsonl (``SUMMARY_KEYS``). ``first`` is None when the paper has no first
    author id (then the author fields are null and ``coauthors`` is empty); ``record`` is the author's
    cache record; ``fetched_at`` is the paper's own lookup time, used when there is no record."""
    if first is None or record is None:
        return {"paper_id": paper_id, "first_author_id": None, "first_author_name": None,
                "n_author_papers": None, "coauthors": [], "fetched_at": fetched_at}
    return {"paper_id": paper_id, "first_author_id": first["author_id"], "first_author_name": first["name"],
            "n_author_papers": record["n_papers"], "coauthors": coauthors_of(first["author_id"], record["papers"]),
            "fetched_at": record["fetched_at"]}


def write_summary(paper_ids: list[str], cache_dir: Path, out: Path) -> list[dict]:
    """Rebuild the summary from the cache: one row per paper (in ``paper_ids`` order) whose first author
    has been fetched or who has none; a paper still waiting for a call is left out. Returns the rows."""
    rows = []
    for pid in paper_ids:
        cached = _read(paper_cache_file(cache_dir, pid))
        if cached is None:
            continue
        first = first_author(cached["paper"])
        record = _read(author_cache_file(cache_dir, first["author_id"])) if first else None
        if first and record is None:
            continue
        rows.append(summary_row(pid, first, record, cached["fetched_at"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, rows)
    return rows


def run(papers_file: Path, cache_dir: Path, summary: Path, limit: int | None = None, interval: float = 1.0,
        max_fail_streak: int = 15, session: Session | None = None) -> dict:
    """The whole job: the paper ids of ``papers_file`` (only the first ``limit`` in file order, if given),
    the fetch (resumable through ``cache_dir``), then ``summary`` rebuilt from the whole cache. Progress
    lines go to the screen and are appended to ``LOG_FILE`` next to the summary. Returns ``fetch_all``'s counts."""
    papers_file, cache_dir, summary = Path(papers_file), Path(cache_dir), Path(summary)
    ids = read_paper_ids(papers_file)
    todo = ids[:limit] if limit else ids
    summary.parent.mkdir(parents=True, exist_ok=True)
    log_file = summary.parent / LOG_FILE

    def log(line: str) -> None:
        print(line, flush=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"{utc_now()} {line}\n")

    log(f"start: {len(todo)} of {len(ids)} papers from {papers_file} | {interval} s between calls | stop after "
        f"{max_fail_streak} failed calls in a row | cache: {cache_dir}")
    session = session or Session(interval=interval, max_fail_streak=max_fail_streak)
    stats = fetch_all(todo, session, cache_dir, log)
    rows = write_summary(ids, cache_dir, summary)
    per_author = stats["seconds"] / max(stats["authors_fetched"], 1)
    log(f"done: papers answered {stats['papers_done']} of {stats['papers']} | authors fetched now "
        f"{stats['authors_fetched']} (cached before: {stats['authors_cached_before']}) | failed calls "
        f"{stats['failed_calls']} | {per_author:.1f} s per author | rows in {summary.name}: {len(rows)}")
    with_lists = [r for r in rows if r["first_author_id"]]
    for r in with_lists[:3]:
        top = ", ".join(f"{c['name']} ({c['n_shared_papers']})" for c in r["coauthors"][:3])
        print(f"  example: {r['first_author_name']}: {r['n_author_papers']} papers, {len(r['coauthors'])} co-authors; top: {top}")
    if with_lists:
        n = sorted(len(r["coauthors"]) for r in with_lists)
        print(f"  co-authors per first author over {len(with_lists)} rows: min {n[0]}, median {n[len(n) // 2]}, max {n[-1]}")
    return stats
