"""What a split leaves for the later stages (elm.stages.split.results), on split v1."""

import pytest

from elm.common.files import sha256_file
from elm.common.runs import UpstreamError
from elm.stages.split import results

pytestmark = pytest.mark.skipif(not results.split_file("v1").exists(), reason="split v1 is not on this machine")


def test_split_v1_and_its_card_agree():
    df = results.load_split("v1")
    card = results.load_card("v1")
    assert tuple(df.columns) == results.COLUMNS and df["paper_id"].is_unique
    assert card["source_run"] == "filter/2026-10-05_qwen3-32b_full" and card["seed"] == 42 and card["n_unknown"] == 300
    assert set(df["split"]) == {"build", "tune", "test", "already_right", "unknown"}
    assert card["counts"] == {k: int((df["split"] == k).sum()) for k in card["counts"]}
    assert card["split_sha256"] == sha256_file(results.split_file("v1"))
    assert len(results.load_split("v1", splits=["build"])) == card["counts"]["build"]


def test_papers_for_joins_the_papers_and_the_filter_answers():
    df = results.load_split("v1", splits=["tune"]).head(4)
    papers, answers = results.papers_for(df, source_run="filter/2026-10-05_qwen3-32b_full")
    assert {p["paper_id"] for p in papers} == set(df["paper_id"])
    assert all(p["split"] == "tune" for p in papers) and set(answers) == set(df["paper_id"])


def test_limit_per_split_keeps_every_group():
    papers = [{"paper_id": str(i), "split": s} for i, s in enumerate(["build"] * 5 + ["tune"] * 3 + ["already_right"])]
    out = results.limit_per_split(papers, 2)
    assert [p["split"] for p in out] == ["build", "build", "tune", "tune", "already_right"]
    assert results.limit_per_split(papers, None) == papers


def test_require_split_checks_the_split_and_its_source_run(capsys):
    df, card = results.require_split("v1", "qwen3-32b")                   # made from the Qwen3-32B filter run
    assert len(df) == sum(card["counts"].values())
    with pytest.raises(UpstreamError, match="made with"):
        results.require_split("v1", "qwen3-8b")                            # another model: stop
    results.require_split("v1", "qwen3-0.6b", smoke=True)                  # a smoke test only warns
    assert "smoke test: continuing" in capsys.readouterr().out
    with pytest.raises(UpstreamError, match="scripts/split/make.py --name v0"):
        results.require_split("v0")                                       # splits are never made on the fly
