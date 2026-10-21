"""What a split leaves for the later stages (elm.stages.split.results): both formats, and split v1."""

import pandas as pd
import pytest

from elm.common.config import ConfigError
from elm.common.files import sha256_file
from elm.common.runs import UpstreamError
from elm.stages.split import results


def test_both_split_formats_are_read_the_same_way():
    v1 = pd.DataFrame({"paper_id": ["a", "b"], "bin": ["0-2", "0-2"], "split": ["build", "test"]})
    v2 = pd.DataFrame({"paper_id": ["a", "b", "c"], "citation_bin": ["0-2", "0-2", "3-4"], "group": ["known", "recalled", "known"],
                       "block_id": [0, 1, 2], "part": ["build", "test", "test"]})
    assert results.part_column(v1) == "split" and results.part_column(v2) == "part"
    assert results.bin_column(v1) == "bin" and results.bin_column(v2) == "citation_bin"
    assert results.summary(v2).loc["0-2", "test"] == 1 and results.summary(v1).loc["0-2", "build"] == 1
    assert results.WRITTEN_COLUMNS["split.csv"] == ("paper_id", "bin", "split", "citation_bin", "group", "block_id", "part")


def test_load_split_filters_parts_and_groups(tmp_dir, monkeypatch):
    v2 = pd.DataFrame({"paper_id": ["a", "b", "c"], "citation_bin": ["0-2", "0-2", "3-4"], "group": ["known", "recalled", "known"],
                       "block_id": [0, 1, 2], "part": ["build", "test", "test"]})
    (tmp_dir / "t").mkdir()
    v2.to_csv(tmp_dir / "t" / results.SPLIT_FILE, index=False)
    monkeypatch.setattr(results, "splits_dir", lambda: tmp_dir)
    assert results.load_split("t", splits=["test"])["paper_id"].tolist() == ["b", "c"]
    assert results.load_split("t", groups=["known"])["paper_id"].tolist() == ["a", "c"]
    assert results.load_split("t", splits=["test"], groups=["known"])["paper_id"].tolist() == ["c"]
    assert results.load_card("t") is None


def test_a_split_with_the_old_group_names_is_read_with_the_new_ones(tmp_dir, monkeypatch):
    """A split made before 2026-10-18 (v2-pilot) stores target / guard / control (frozen, never edited): load_split
    and papers_of return known / recalled / unknown (label/results.OLD_GROUP_NAMES), and an old group name asked
    for (an old experiment file's ``papers.groups``) selects the same papers as the new one."""
    old = pd.DataFrame({"paper_id": ["a", "b", "c"], "citation_bin": ["0-2", "0-2", "3-4"], "group": ["target", "guard", "control"],
                        "block_id": [0, 1, 2], "part": ["build", "tune", "test"]})
    (tmp_dir / "old").mkdir()
    old.to_csv(tmp_dir / "old" / results.SPLIT_FILE, index=False)
    monkeypatch.setattr(results, "splits_dir", lambda: tmp_dir)
    df = results.load_split("old")
    assert df["group"].tolist() == ["known", "recalled", "unknown"]
    assert results.load_split("old", groups=["target"])["paper_id"].tolist() == results.load_split("old", groups=["known"])["paper_id"].tolist() == ["a"]
    papers = [{"paper_id": p, "title": p} for p in "abc"]
    new = results.papers_of(df, ["build", "tune", "test"], ["known", "unknown"], papers=papers)
    assert [(p["paper_id"], p["group"]) for p in new] == [("a", "known"), ("c", "unknown")]
    assert results.papers_of(old, ["build", "tune", "test"], {"target": None, "control": None}, papers=papers) == new
    assert results.papers_of(old, ["build", "tune", "test"], ["known", "unknown"], papers=papers) == new


needs_v1 = pytest.mark.skipif(not results.split_file("v1").exists(), reason="split v1 is not on this machine")


@pytest.mark.real_data
@needs_v1
def test_split_v1_and_its_card_agree():
    df = results.load_split("v1")
    card = results.load_card("v1")
    assert tuple(df.columns) == results.COLUMNS and df["paper_id"].is_unique
    assert card["source_run"] == "filter/2026-10-05_qwen3-32b_full" and card["seed"] == 42 and card["n_unknown"] == 300
    assert set(df["split"]) == {"build", "tune", "test", "already_right", "unknown"}
    assert card["counts"] == {k: int((df["split"] == k).sum()) for k in card["counts"]}
    assert card["split_sha256"] == sha256_file(results.split_file("v1"))
    assert len(results.load_split("v1", splits=["build"])) == card["counts"]["build"]


@pytest.mark.real_data
@needs_v1
def test_require_split_checks_the_split_and_its_source_run(capsys):
    df, card = results.require_split("v1", "qwen3-32b")                   # made from the Qwen3-32B filter run
    assert len(df) == sum(card["counts"].values())
    with pytest.raises(UpstreamError, match="made with"):
        results.require_split("v1", "qwen3-8b")                            # another model: stop
    results.require_split("v1", "qwen3-0.6b", smoke=True)                  # a smoke test only warns
    assert "smoke test: continuing" in capsys.readouterr().out
    with pytest.raises(UpstreamError, match="scripts/split/make.py --name v0"):
        results.require_split("v0")                                       # splits are never made on the fly


def test_a_run_that_names_no_split_is_refused():
    """No stage has a default split (the old default v2 never existed): no name is a ConfigError naming the two ways."""
    for name in (None, ""):
        with pytest.raises(ConfigError, match="no split named: give split: in the experiment file or --split-tag"):
            results.require_split(name, "qwen3-32b")


def test_papers_of_selects_parts_and_groups_in_paper_order():
    """The one paper selection of the later stages: parts x groups, a limit per group spaced through the group,
    the order of papers_9108.csv, ``part`` and ``group`` added; a v1 split (no part, no group) is refused."""
    from elm.authorship.papers import load_candidate_papers
    papers = load_candidate_papers(12)
    ids = [p["paper_id"] for p in papers]
    parts = ["build"] * 6 + ["tune"] * 4 + ["test"] * 2
    groups = ["known", "unknown"] * 6
    df = pd.DataFrame({"paper_id": ids[::-1], "part": parts[::-1], "group": groups[::-1]})   # split order != paper order
    got = results.papers_of(df, ["build"], ["known"], papers=papers)
    want = [i for i, pa, g in zip(ids[::-1], parts[::-1], groups[::-1]) if pa == "build" and g == "known"]
    assert [p["paper_id"] for p in got] == [i for i in ids if i in want]                     # paper order
    assert all(p["part"] == "build" and p["group"] == "known" and "title" in p for p in got)
    assert len(results.papers_of(df, ["build", "tune"], ["known", "unknown"], papers=papers)) == 10
    assert len(results.papers_of(df, ["build"], ["known", "unknown"], limit=2, papers=papers)) == 4   # 2 per group
    one = results.papers_of(df, ["build", "tune"], {"known": 1, "unknown": 0}, papers=papers)   # 0 = left out
    assert sorted((p["part"], p["group"]) for p in one) == [("build", "known"), ("tune", "known")]
    with pytest.raises(UpstreamError, match="not a split from a label run"):
        results.papers_of(pd.DataFrame({"paper_id": ids, "bin": "0-2", "split": "build"}), ["build"], ["known"])


def test_papers_of_keeps_some_bins_and_some_ids_before_the_limits():
    """The vector sources of the pilot (user, 2026-10-15): ``bins`` keeps only those citation bins, ``only`` the
    papers whose ids are allowed (the vectors stage passes the label run's tightened known papers), both before a
    limit spaces its papers. Toy split: 6 build known papers, bins 0-2 / 3-4 alternating."""
    from elm.authorship.papers import load_candidate_papers
    papers = load_candidate_papers(6)
    ids = [p["paper_id"] for p in papers]
    df = pd.DataFrame({"paper_id": ids, "citation_bin": ["0-2", "3-4"] * 3, "group": "known", "block_id": range(6), "part": "build"})
    assert [p["paper_id"] for p in results.papers_of(df, ["build"], ["known"], papers=papers, bins="all")] == ids
    low = results.papers_of(df, ["build"], ["known"], papers=papers, bins=["0-2"])
    assert [p["paper_id"] for p in low] == [ids[0], ids[2], ids[4]]                      # the split's bin column decides
    assert results.papers_of(df, ["build"], ["known"], papers=papers, bins=["4097+"]) == []
    tight = results.papers_of(df, ["build"], ["known"], papers=papers, only={ids[1], ids[3], "nope"})
    assert [p["paper_id"] for p in tight] == [ids[1], ids[3]]
    assert results.papers_of(df, ["build"], ["known"], papers=papers, only=set()) == []
    both = results.papers_of(df, ["build"], ["known"], papers=papers, bins=["3-4"], only={ids[1], ids[2]})
    assert [p["paper_id"] for p in both] == [ids[1]]
    assert [p["paper_id"] for p in results.papers_of(df, ["build"], ["known"], limit=2, papers=papers, bins=["0-2"])] == [ids[0], ids[4]]
