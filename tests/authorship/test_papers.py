"""The papers: choosing the candidates, the prepared files (elm.authorship.papers)."""

import json

import pytest

from elm.authorship.papers import (
    PAPER_COLUMNS, PAPERS_FILE, load_candidate_papers, mc_file_name, select_candidates, write_candidates,
)

# 3 bins with 4, 3 and 2 papers, stored in mixed order
PAPERS = [{"paper_id": f"p{i}", "citation_bin": b}
          for i, b in enumerate(["lo", "hi", "lo", "mid", "lo", "mid", "hi", "lo", "mid"])]
BINS = ["lo", "mid", "hi"]


@pytest.mark.parametrize("per_bin", ["all", "ALL", None])
def test_select_all_takes_every_paper_in_bin_order(per_bin):
    chosen = select_candidates(PAPERS, BINS, per_bin, seed=42)
    assert [p["paper_id"] for p in chosen] == ["p0", "p2", "p4", "p7", "p3", "p5", "p8", "p1", "p6"]
    # the seed plays no role when every paper is taken
    assert chosen == select_candidates(PAPERS, BINS, per_bin, seed=7)


def test_select_number_is_a_seeded_sample_per_bin():
    a = select_candidates(PAPERS, BINS, 2, seed=42)
    assert [p["citation_bin"] for p in a] == ["lo", "lo", "mid", "mid", "hi", "hi"]
    assert a == select_candidates(PAPERS, BINS, 2, seed=42)          # same seed, same papers
    assert a == select_candidates(PAPERS, BINS, "2", seed=42)        # a number written as text is fine


def test_select_number_too_large_is_an_error():
    with pytest.raises(ValueError):
        select_candidates(PAPERS, BINS, 3, seed=42)                  # "hi" has only 2 papers


def test_write_candidates_writes_the_papers_and_one_file_per_mode(tmp_dir):
    chosen = [{"paper_id": "p0", "title": "T", "year": 2000, "field": "physics", "citations": 3,
               "citation_bin": "3-4", "authors": ["Ann Lee", "Bo Chén"]}]
    items = {"random_field": [{"paper_id": "p0", "mode": "random_field"}]}
    written = write_candidates(chosen, items, out_dir=tmp_dir)
    assert [p.name for p in written] == [PAPERS_FILE, mc_file_name("random_field")]
    header, row = (tmp_dir / PAPERS_FILE).read_text(encoding="utf-8").splitlines()
    assert header.split(",") == PAPER_COLUMNS and "Bo Chén" in row
    assert json.loads((tmp_dir / "mc_random_field.jsonl").read_text(encoding="utf-8")) == items["random_field"][0]


def test_load_candidate_papers_limit_is_evenly_spaced(papers):
    every = load_candidate_papers()
    five = load_candidate_papers(limit=5)
    assert len(every) == 9108 and len(five) == 5
    assert five[0] == every[0] and five[-1] == every[-1]               # lowest and highest citation bin
    assert set(five[0]) == {"paper_id", "title", "year", "field", "citations", "citation_bin", "authors"}


def test_bins_in_order_follows_base_yaml_and_keeps_an_unknown_bin_at_the_end():
    from elm.authorship.papers import bins_in_order
    assert bins_in_order(["4097+", "0-2", "0-2", "129-256", None, float("nan")]) == ["0-2", "129-256", "4097+"]
    assert bins_in_order(["odd", "3-4", "a-odd"]) == ["3-4", "a-odd", "odd"]      # unknown bins sorted, at the end
