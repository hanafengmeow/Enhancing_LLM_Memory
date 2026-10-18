"""Merging shards (elm.common.shard_merge) on toy shard runs: the expected counts added up, the rows in the order of the
paper list with the lines verbatim (streamed when every shard is in order, sorted when one is not, compressed shards
read like plain ones), the run card, and every refusal (a missing shard, one that is not complete or not the shard its
name says, another setting, another commit git cannot compare, a paper in two shards or missing, a torn line, a copied
file that differs, a merge into a shard folder)."""

import json

import pytest

from elm.common import runs, shard_merge, shards
from elm.common.shard_merge import MergeSpec, ShardMergeError, merge_shards

PAPERS = [f"p{i}" for i in range(10)]
ROWS = "rows.jsonl"


def test_expected_counts_add_up():
    cards = [{"expected": {"open": 3, "noise": 1, "mc": {"team": 12, "team_b": 4}, "note": "x"}},
             {"expected": {"open": 2, "noise": 0, "mc": {"team": 8}, "note": "x"}}]
    assert shard_merge.sum_expected(cards) == {"open": 5, "noise": 1, "mc": {"team": 20, "team_b": 4}, "note": "x"}
    assert shard_merge.sum_expected([{"expected": None}, {}]) == {}
    with pytest.raises(ShardMergeError, match="cannot be added"):
        shard_merge.sum_expected([{"expected": {"note": "x"}}, {"expected": {"note": "y"}}])


# ── the merge on toy shard runs ─────────────────────────────────────────────

def write_shard(out_dir, k, n, papers, settings=None, status="complete", commit="c0ffee", card_extra=None, grid="GRID\n"):
    """A toy shard run: rows.jsonl with one row per paper (in the order given), grid.txt, and its run card."""
    d = shards.shard_dir(out_dir, k, n)
    d.mkdir(parents=True, exist_ok=True)
    (d / ROWS).write_text("".join(json.dumps({"paper_id": p, "value": f"{p}-{k}", "batch_id": k}) + "\n" for p in papers), encoding="utf-8")
    (d / "grid.txt").write_text(grid, encoding="utf-8")
    card = {"run_id": d.name, "date": "2026-10-16", "step": "toy", "model": "m", "status": status,
            "settings": {"limit": None, "batch_size": 4, "shard": {"k": k, "n": n}}, "upstream_runs": ["filter/x"],
            "expected": {"rows": len(papers)}, "shard": {"k": k, "n": n}, "git_commit": commit, **(settings or {}), **(card_extra or {})}
    (d / runs.RUN_CARD).write_text(json.dumps(card), encoding="utf-8")
    return d


def toy_spec(expected=PAPERS):
    index = {p: i for i, p in enumerate(PAPERS)}

    def summarize(d):
        n = sum(1 for _ in open(d / ROWS, encoding="utf-8"))
        card = runs.read_run_card(d)
        runs.write_run_card(d, n_papers=n, status=runs.COMPLETE if n == card["expected"]["rows"] else runs.PARTIAL)

    return MergeSpec(stage="toy", row_files=lambda d: [ROWS] if (d / ROWS).exists() else [],
                     order_key=lambda f, r: (index[r["paper_id"]],), summarize=summarize,
                     expected_papers={ROWS: list(expected)}, copied_files=("grid.txt", "absent.txt"))


def three_shards(out_dir, **kw):
    return [write_shard(out_dir, k, 3, shards.take_shard(PAPERS, (k, 3)), **kw) for k in (1, 2, 3)]


def test_merge_puts_the_rows_in_paper_order_and_writes_the_card(tmp_dir, capsys):
    out = tmp_dir / "2026-10-16_m_full"
    dirs = three_shards(out)
    report = merge_shards(toy_spec(), out, 3)
    rows = [json.loads(ln) for ln in (out / ROWS).read_text(encoding="utf-8").splitlines()]
    assert [r["paper_id"] for r in rows] == PAPERS                                   # the unsharded order
    assert [r["batch_id"] for r in rows] == [1, 2, 3, 1, 2, 3, 1, 2, 3, 1]           # the lines verbatim: a shard's batch ids stay
    lines = {ln for d in dirs for ln in (d / ROWS).read_text(encoding="utf-8").splitlines()}
    assert set((out / ROWS).read_text(encoding="utf-8").splitlines()) == lines
    assert (out / "grid.txt").read_text(encoding="utf-8") == "GRID\n" and not (out / "absent.txt").exists()
    card = runs.read_run_card(out)
    assert card["status"] == "complete" and card["shard"] is None and card["settings"]["shard"] is None
    assert card["shards"] == [str(d.resolve()) for d in dirs] or card["shards"] == [runs.run_ref(d) for d in dirs]
    assert card["expected"] == {"rows": 10} and card["n_papers"] == 10 and card["settings"]["batch_size"] == 4
    assert card["upstream_runs"] == ["filter/x"] and card["model"] == "m" and card["date"] == "2026-10-16" and card["run_id"] == out.name
    assert report["rows"] == {ROWS: 10} and report["copied"] == ["grid.txt"]
    assert "merged 3 shards" in capsys.readouterr().out
    assert all((d / ROWS).exists() for d in dirs)                                    # the shard folders stay


def test_refusals(tmp_dir):
    out = tmp_dir / "2026-10-16_m_full"
    with pytest.raises(ShardMergeError, match="shard 1 of 3 is missing"):
        merge_shards(toy_spec(), out, 3)
    write_shard(out, 1, 3, shards.take_shard(PAPERS, (1, 3)))
    write_shard(out, 2, 3, shards.take_shard(PAPERS, (2, 3)))
    with pytest.raises(ShardMergeError, match="shard 3 of 3 is missing"):
        merge_shards(toy_spec(), out, 3)
    write_shard(out, 3, 3, shards.take_shard(PAPERS, (3, 3)), status="started")
    with pytest.raises(ShardMergeError, match="shard 3 of 3 .* is not complete"):
        merge_shards(toy_spec(), out, 3)
    write_shard(out, 3, 3, shards.take_shard(PAPERS, (3, 3)), settings={"settings": {"limit": None, "batch_size": 8, "shard": {"k": 3, "n": 3}}})
    with pytest.raises(ShardMergeError, match=r"other settings.*\n.*batch_size: shard 1 has 4, shard 3 has 8"):
        merge_shards(toy_spec(), out, 3)
    write_shard(out, 3, 3, shards.take_shard(PAPERS, (3, 3)), card_extra={"shard": {"k": 2, "n": 3}})
    with pytest.raises(ShardMergeError, match="is not shard 3 of 3"):
        merge_shards(toy_spec(), out, 3)
    write_shard(out, 3, 3, shards.take_shard(PAPERS, (3, 3)), card_extra={"model": "other"})
    with pytest.raises(ShardMergeError, match="differs from shard 1 in model"):
        merge_shards(toy_spec(), out, 3)
    write_shard(out, 3, 3, shards.take_shard(PAPERS, (3, 3)), commit="deadbeef")      # another commit: git cannot compare the two
    with pytest.raises(ShardMergeError, match="shard 3 was written by commit deadbeef.*git cannot compare"):
        merge_shards(toy_spec(), out, 3)
    write_shard(out, 3, 3, shards.take_shard(PAPERS, (3, 3)), grid="OTHER\n")
    with pytest.raises(ShardMergeError, match="grid.txt differs between shard 1 and shard 3"):
        merge_shards(toy_spec(), out, 3)
    write_shard(out, 3, 3, ["p1", *shards.take_shard(PAPERS, (3, 3))])                # p1 is shard 2's
    with pytest.raises(ShardMergeError, match=r"1 papers are in shard 2 and in shard 3 \(e.g. p1\)"):
        merge_shards(toy_spec(), out, 3)
    write_shard(out, 3, 3, shards.take_shard(PAPERS, (3, 3))[:-1])                     # p8 missing
    with pytest.raises(ShardMergeError, match=r"1 missing \(e.g. p8\), 0 unexpected"):
        merge_shards(toy_spec(), out, 3)
    d3 = write_shard(out, 3, 3, shards.take_shard(PAPERS, (3, 3)))
    with open(d3 / ROWS, "a", encoding="utf-8") as f:
        f.write('{"paper_id": "p8", "val')                                             # a torn last line
    with pytest.raises(ShardMergeError, match="torn line"):
        merge_shards(toy_spec(), out, 3)
    write_shard(out, 3, 3, shards.take_shard(PAPERS, (3, 3)))
    with pytest.raises(ShardMergeError, match="itself a shard folder"):
        merge_shards(toy_spec(), shards.shard_dir(out, 1, 3), 3)
    with pytest.raises(ShardMergeError, match="at least 2 shards"):
        merge_shards(toy_spec(), out, 1)
    assert not (out / ROWS).exists()                                                  # nothing was written by a refused merge


def test_a_paper_set_other_than_expected_is_refused(tmp_dir):
    out = tmp_dir / "2026-10-16_m_full"
    three_shards(out)
    with pytest.raises(ShardMergeError, match=r"0 missing, 1 unexpected \(e.g. p9\)"):
        merge_shards(toy_spec(expected=PAPERS[:-1]), out, 3)


def test_a_merge_whose_rows_do_not_add_up_is_not_complete(tmp_dir):
    out = tmp_dir / "2026-10-16_m_full"
    three_shards(out, card_extra={"expected": {"rows": 5}})                            # the shards claim more rows than they hold
    with pytest.raises(ShardMergeError, match="not complete after the merge"):
        merge_shards(toy_spec(), out, 3)


def test_commits_that_differ_only_in_docs_are_allowed(tmp_dir, monkeypatch):
    """The rule of runs.check_code_commit: shards written by two commits merge when no file that can change
    the rows differs between them (provenance.output_changes), and are refused otherwise."""
    out = tmp_dir / "2026-10-16_m_full"
    three_shards(out)
    write_shard(out, 2, 3, shards.take_shard(PAPERS, (2, 3)), commit="deadbeef")
    monkeypatch.setattr(shard_merge, "output_changes", lambda old, new, exp: [])            # git: only a README differs
    merge_shards(toy_spec(), out, 3)
    assert runs.read_run_card(out)["status"] == "complete"
    again = tmp_dir / "2026-10-16_m_again"
    three_shards(again)
    write_shard(again, 2, 3, shards.take_shard(PAPERS, (2, 3)), commit="deadbeef")
    monkeypatch.setattr(shard_merge, "output_changes", lambda old, new, exp: ["src/elm/x.py"])
    with pytest.raises(ShardMergeError, match="files that can change the rows differ: src/elm/x.py"):
        merge_shards(toy_spec(), again, 3)


def test_shards_in_order_merge_as_streams_and_out_of_order_ones_are_sorted(tmp_dir):
    """write_merged streams sorted shards (heapq.merge: a file of tens of GB never sits in memory) and sorts the rows of
    a shard written out of order: the merged file is the same either way; a compressed shard (files.compress_jsonl,
    a finished run's rows) is read like a plain one."""
    from elm.common.files import compress_jsonl
    out = tmp_dir / "2026-10-16_m_full"
    dirs = three_shards(out)
    assert all(shard_merge.check_file(toy_spec(), ROWS, dirs) for _ in [0])               # every shard in paper order
    merge_shards(toy_spec(), out, 3)
    want = (out / ROWS).read_bytes()
    out2 = tmp_dir / "2026-10-16_m_back"
    dirs2 = [write_shard(out2, k, 3, list(reversed(shards.take_shard(PAPERS, (k, 3))))) for k in (1, 2, 3)]
    assert shard_merge.check_file(toy_spec(), ROWS, dirs2) is False                      # written backwards: sorted in memory
    compress_jsonl(dirs2[0] / ROWS)
    merge_shards(toy_spec(), out2, 3)
    assert (out2 / ROWS).read_bytes() == want
    # every shard compressed (a steer run's shards): the merged file is written compressed, no plain copy on disk
    import gzip
    out3 = tmp_dir / "2026-10-16_m_gz"
    for d in three_shards(out3):
        compress_jsonl(d / ROWS)
    spec = toy_spec()
    spec.row_files = lambda d: [ROWS] if (d / ROWS).exists() or (d / (ROWS + ".gz")).exists() else []

    def summarize(d):                                   # the toy summary reads the merged rows in either form
        from elm.common.files import iter_lines
        runs.write_run_card(d, n_papers=sum(1 for _ in iter_lines(d / ROWS)), status=runs.COMPLETE)
    spec.summarize = summarize
    merge_shards(spec, out3, 3)
    assert not (out3 / ROWS).exists() and gzip.decompress((out3 / (ROWS + ".gz")).read_bytes()) == want
    assert not list(out3.glob(".*tmp*"))
