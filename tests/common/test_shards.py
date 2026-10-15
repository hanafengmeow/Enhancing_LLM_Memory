"""Sharding and merging (elm.common.shards): --shard K/N parsed and refused, the shard's tag and folder, the paper
share (every citation bin in every shard), the expected counts added up, and the merge on toy shard runs: the rows
in the order of the paper list with the lines verbatim, the run card, and every refusal (a missing shard, one that is
not complete or not the shard its name says, another setting, another commit git cannot compare, a paper in two
shards or missing, a torn line, a copied file that differs, a merge into a shard folder)."""

import json

import pytest

from elm.common import runs, shards
from elm.common.config import ConfigError
from elm.common.shards import MergeSpec, ShardMergeError, merge_shards

PAPERS = [f"p{i}" for i in range(10)]
ROWS = "rows.jsonl"


def test_parse_shard():
    assert shards.parse_shard("2/3") == (2, 3) and shards.parse_shard(" 1 / 2 ") == (1, 2)
    for bad, msg in (("0/3", "1 <= K <= N"), ("4/3", "1 <= K <= N"), ("1/1", "N >= 2"), ("x", "K/N"), ("2", "K/N")):
        with pytest.raises(ConfigError, match=msg):
            shards.parse_shard(bad)


def test_the_shard_s_tag_folder_and_card():
    assert shards.shard_tag("v3-measure", (2, 3)) == "v3-measure.shard2of3" and shards.shard_tag("v3-measure", None) == "v3-measure"
    with pytest.raises(ConfigError, match="already names a shard"):
        shards.shard_tag("v3-measure.shard1of3", (1, 3))
    d = shards.shard_dir("/x/2026-10-16_qwen3-32b_v3-measure", 3, 4)
    assert d.name == "2026-10-16_qwen3-32b_v3-measure.shard3of4" and str(d.parent) == "/x"
    assert shards.shard_of_name(d.name) == (3, 4) and shards.shard_of_name("2026-10-16_m_full") is None
    assert shards.plain_name(d.name) == "2026-10-16_qwen3-32b_v3-measure" and shards.plain_name("a_b_c") == "a_b_c"
    assert shards.shard_card((1, 2)) == {"k": 1, "n": 2} and shards.shard_card(None) is None
    assert shards.shard_of_card({"shard": {"k": 2, "n": 5}}) == (2, 5) and shards.shard_of_card({"shard": None}) is None
    assert shards.shard_of_card(None) is None


def test_every_shard_spans_every_citation_bin():
    """The papers are stored bin by bin; shard K takes papers K, K+N, ... so each shard holds papers of every bin
    (13 bins of 3 papers, 3 shards: each shard gets one paper of every bin)."""
    assert shards.take_shard(list(range(10)), (1, 3)) == [0, 3, 6, 9]
    assert shards.take_shard(list(range(10)), (2, 3)) == [1, 4, 7] and shards.take_shard(list(range(10)), (3, 3)) == [2, 5, 8]
    assert shards.take_shard(list(range(4)), None) == [0, 1, 2, 3]
    papers = [{"bin": b, "i": i} for b in range(13) for i in range(3)]
    for k in (1, 2, 3):
        part = shards.take_shard(papers, (k, 3))
        assert len(part) == 13 and sorted(p["bin"] for p in part) == list(range(13))
    together = [p for k in (1, 2, 3) for p in shards.take_shard(papers, (k, 3))]
    assert sorted(together, key=lambda p: (p["bin"], p["i"])) == papers              # every paper exactly once


def test_expected_counts_add_up():
    cards = [{"expected": {"open": 3, "noise": 1, "mc": {"team": 12, "team_b": 4}, "note": "x"}},
             {"expected": {"open": 2, "noise": 0, "mc": {"team": 8}, "note": "x"}}]
    assert shards.sum_expected(cards) == {"open": 5, "noise": 1, "mc": {"team": 20, "team_b": 4}, "note": "x"}
    assert shards.sum_expected([{"expected": None}, {}]) == {}
    with pytest.raises(ShardMergeError, match="cannot be added"):
        shards.sum_expected([{"expected": {"note": "x"}}, {"expected": {"note": "y"}}])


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
    monkeypatch.setattr(shards, "output_changes", lambda old, new, exp: [])            # git: only a README differs
    merge_shards(toy_spec(), out, 3)
    assert runs.read_run_card(out)["status"] == "complete"
    again = tmp_dir / "2026-10-16_m_again"
    three_shards(again)
    write_shard(again, 2, 3, shards.take_shard(PAPERS, (2, 3)), commit="deadbeef")
    monkeypatch.setattr(shards, "output_changes", lambda old, new, exp: ["src/elm/x.py"])
    with pytest.raises(ShardMergeError, match="files that can change the rows differ: src/elm/x.py"):
        merge_shards(toy_spec(), again, 3)
