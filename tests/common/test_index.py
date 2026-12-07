"""data/INDEX.md, rebuilt from the run cards, keeping other clones' runs that are not in git (elm.common.index)."""

from elm.common import index, runs

from .conftest import git_repo, sh


def test_index_is_rebuilt_from_every_run_card(tmp, monkeypatch):
    monkeypatch.setattr(runs, "path", lambda key: tmp)
    git_repo(tmp)                                                      # which runs git tracks decides their links
    r1 = tmp / "runs" / "filter" / "2026-10-05_m_full"
    r2 = tmp / "runs" / "filter" / "2026-10-04_m_smoke5"
    r3 = tmp / "runs" / "vectors" / "caa" / "2026-10-06_m_full"
    for r in (r1, r2, r3):
        r.mkdir(parents=True)
    runs.write_run_card(r1, date="2026-10-05", model="m", n_papers=10, one_line_result="first", status="complete")
    runs.write_run_card(r2, date="2026-10-04", model="m", n_papers=5, one_line_result="a | b", status="started")
    runs.write_run_card(r3, date="2026-10-06", model="m")               # not summarised yet
    sh(tmp, "add", "runs/filter/2026-10-05_m_full/run.json", "runs/vectors/caa/2026-10-06_m_full/run.json")
    runs.write_run_card(r3, one_line_result=None)                      # every card write rebuilds the index
    index_md = tmp / index.INDEX_FILE
    rows = [ln for ln in index_md.read_text(encoding="utf-8").splitlines() if ln.startswith("| 20")]
    assert len(rows) == 3 and rows[0].startswith("| 2026-10-04 | filter") and "first" in rows[1]
    assert "[2026-10-05_m_full](runs/filter/2026-10-05_m_full/)" in rows[1]
    assert "| vectors | [2026-10-06_m_full](runs/vectors/caa/2026-10-06_m_full/)" in rows[2]
    assert "| filter | 2026-10-04_m_smoke5 (not in git; status started) |" in rows[0]   # no link to a folder GitHub lacks
    assert "(not summarised yet)" in rows[2] and "a / b" in rows[0]   # a "|" would break the table
    assert "without a link is not in git" in index_md.read_text(encoding="utf-8")
    (tmp / index.INDEX_FILE).write_text("edited by hand", encoding="utf-8")
    lines = index.rebuild_index().read_text(encoding="utf-8").splitlines()
    assert sum(ln.startswith("| 20") for ln in lines) == 3 and "edited by hand" not in lines   # rebuilt in full
    monkeypatch.setattr(index, "tracked_files", lambda *a: None)       # not a git repository: every run is linked
    assert "[2026-10-04_m_smoke5](runs/filter/2026-10-04_m_smoke5/)" in index.rebuild_index().read_text(encoding="utf-8")


def test_a_shard_and_a_merged_run_are_shown_as_such(tmp, monkeypatch):
    monkeypatch.setattr(runs, "path", lambda key: tmp)
    monkeypatch.setattr(index, "tracked_files", lambda *a: None)
    shard = tmp / "runs" / "filter" / "2026-10-16_m_full.shard1of3"
    merged = tmp / "runs" / "filter" / "2026-10-16_m_full"
    for r in (shard, merged):
        r.mkdir(parents=True)
    runs.write_run_card(shard, date="2026-10-16", model="m", status="complete", shard={"k": 1, "n": 3})
    runs.write_run_card(merged, date="2026-10-16", model="m", status="complete", shard=None, shards=[runs.run_ref(shard)] * 3)
    rows = [ln for ln in (tmp / index.INDEX_FILE).read_text(encoding="utf-8").splitlines() if ln.startswith("| 20")]
    assert "| filter, merged from 3 shards | [2026-10-16_m_full]" in rows[0]
    assert "| filter, shard 1 of 3 | [2026-10-16_m_full.shard1of3]" in rows[1]


def test_cards_outside_data_runs_leave_the_index_alone(tmp, monkeypatch):
    monkeypatch.setattr(runs, "path", lambda key: tmp / "data")
    runs.write_run_card(tmp, model="m")                                # a test folder, not under data/runs/
    assert not (tmp / "data" / index.INDEX_FILE).exists()


def test_a_rebuild_keeps_the_committed_rows_of_runs_this_clone_does_not_hold(tmp, monkeypatch):
    """Explorer's clone holds steer shards that are not in git; any other clone (AICR, Delta, the laptop) lacks their
    folders, and a plain rebuild there dropped their rows (2026-12-07: AICR's sync dropped 8). The rebuild keeps the
    last commit's rows of runs this clone does not hold, and rebuilds the rows of the runs it does hold."""
    monkeypatch.setattr(runs, "path", lambda key: tmp)
    git_repo(tmp)
    other = "| 2026-10-18 | steer, shard 1 of 4 | 2026-10-18_m_full.shard1of4 (not in git; status started) | m |  | x |"
    stale = "| 2026-10-05 | filter | [2026-10-05_m_full](runs/filter/2026-10-05_m_full/) | m | 10 | old result |"
    (tmp / index.INDEX_FILE).write_text(index.INDEX_HEADER + stale + "\n" + other + "\n", encoding="utf-8")
    sh(tmp, "add", index.INDEX_FILE)
    sh(tmp, "commit", "-q", "-m", "index")
    held = tmp / "runs" / "filter" / "2026-10-05_m_full"
    held.mkdir(parents=True)
    runs.write_run_card(held, date="2026-10-05", model="m", n_papers=10, one_line_result="new result", status="complete")
    rows = [ln for ln in index.rebuild_index().read_text(encoding="utf-8").splitlines() if ln.startswith("| 20")]
    assert rows[1] == other                                            # another clone's run: its committed row, as it was
    assert len(rows) == 2 and "new result" in rows[0] and "old result" not in rows[0]   # a run held here: rebuilt
    gone = "| 2026-10-06 | vectors | [2026-10-06_m_x](runs/vectors/caa/2026-10-06_m_x/) | m |  | deleted |"
    (tmp / index.INDEX_FILE).write_text(index.INDEX_HEADER + gone + "\n" + other + "\n", encoding="utf-8")
    sh(tmp, "commit", "-q", "-am", "a committed run, deleted since")
    rows = [ln for ln in index.rebuild_index().read_text(encoding="utf-8").splitlines() if ln.startswith("| 20")]
    assert gone not in rows and other in rows                         # a linked run gone from the clone was deleted
