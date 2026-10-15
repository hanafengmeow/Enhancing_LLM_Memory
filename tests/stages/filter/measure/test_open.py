"""The open question's helpers (elm.stages.filter.measure.open): the papers of the noise re-run are drawn from the
whole list and restricted to the papers a run answers, so the shards of a sharded run together re-answer exactly the
papers an unsharded run would (the asking itself is tested in test_run.py)."""

from elm.common.files import spaced_indexes
from elm.common.shards import take_shard
from elm.stages.filter.measure.open import noise_papers

PAPERS = [{"paper_id": f"p{i}"} for i in range(7)]


def test_noise_papers_are_the_unsharded_choice_split_over_the_shards():
    chosen = noise_papers(PAPERS, PAPERS, 4)
    assert [p["paper_id"] for p in chosen] == ["p0", "p2", "p4", "p6"] == [f"p{i}" for i in spaced_indexes(7, 4)]
    shares = [noise_papers(PAPERS, take_shard(PAPERS, (k, 3)), 4) for k in (1, 2, 3)]
    assert [[p["paper_id"] for p in s] for s in shares] == [["p0", "p6"], ["p4"], ["p2"]]   # its share, in list order
    assert sorted(p["paper_id"] for s in shares for p in s) == ["p0", "p2", "p4", "p6"]       # together: the same papers once
    assert noise_papers(PAPERS, PAPERS, 0) == [] and len(noise_papers(PAPERS, PAPERS, 100)) == 7
