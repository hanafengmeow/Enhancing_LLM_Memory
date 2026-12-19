"""Tests for format_changing.evaluate.strata (Paper and PopQA cohorts, bands, and blocks)."""

from __future__ import annotations

import pytest

from format_changing.common.examples import FEWSHOT_IDS
from format_changing.common.inputs import load_papers, load_popqa
from format_changing.evaluate.strata import (
    CITATION_BINS,
    LONG_TAIL_BINS,
    PAPER_COHORTS,
    POPQA_COHORTS,
    POPQA_SPOP_BANDS,
    paper_blocks,
    paper_cohort_masks,
    paper_strata_masks,
    popqa_blocks,
    popqa_cohort_masks,
    popqa_strata_masks,
    spop_band,
)


class TestSpopBand:
    @pytest.mark.parametrize(
        ("s_pop", "expected"),
        [
            (0, "0-9"),
            (9, "0-9"),
            (10, "10-99"),
            (99, "10-99"),
            (100, "100-999"),
            (999, "100-999"),
            (1000, "1000-9999"),
            (9999, "1000-9999"),
            (10000, "10000-99999"),
            (99999, "10000-99999"),
            (100000, ">=100000"),
            (500000, ">=100000"),
        ],
    )
    def test_boundaries(self, s_pop, expected):
        assert spop_band(s_pop) == expected

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            spop_band(-1)


class TestPopQABlocks:
    def test_transitive_union_find(self):
        rows = [
            {"subject_key": "Q1", "question": "A?"},
            {"subject_key": "Q2", "question": "A?"},  # shares question with 0
            {"subject_key": "Q2", "question": "B?"},  # shares subject with 1
            {"subject_key": "Q3", "question": "B?"},  # shares question with 2 -> transitive to 0
            {"subject_key": "Q4", "question": "C?"},  # disconnected component
        ]
        blocks = popqa_blocks(rows)
        assert len(blocks) == 5
        assert blocks[0] == blocks[1] == blocks[2] == blocks[3]
        assert blocks[4] != blocks[0]

    def test_empty(self):
        assert popqa_blocks([]) == []


class TestPaperStrataRealInputs:
    def test_cohorts_and_blocks(self, real_inputs):
        papers = load_papers(real_inputs)
        masks = paper_cohort_masks(papers)
        assert tuple(masks.keys()) == PAPER_COHORTS
        assert sum(masks["all_9108"]) == 9108
        assert sum(masks["non_example_9105"]) == 9105
        assert sum(masks["minyan_test_6374"]) == 6374
        assert sum(masks["split_v3_test_3829"]) == 3829
        assert sum(masks["split_v3_test_3828_no_fewshot"]) == 3828
        assert sum(masks["both_test_2683"]) == 2683
        assert "citations_le_32" in PAPER_COHORTS
        assert len(PAPER_COHORTS) == 7
        assert sum(masks["citations_le_32"]) == sum(
            p["citation_bin"] in LONG_TAIL_BINS for p in papers
        )

        # None of FEWSHOT_IDS appear in non_example_9105 or minyan_test_6374
        for idx, p in enumerate(papers):
            if p["paper_id"] in FEWSHOT_IDS:
                assert not masks["non_example_9105"][idx]
                assert not masks["minyan_test_6374"][idx]
                assert not masks["split_v3_test_3828_no_fewshot"][idx]

        blocks = paper_blocks(papers)
        assert len(blocks) == 9108
        assert all(isinstance(b, str) and b for b in blocks)

    def test_strata_masks_complete(self, real_inputs):
        papers = load_papers(real_inputs)
        entries = paper_strata_masks(papers)
        by_key = {(g, v): m for g, v, m in entries}
        assert len(by_key) == len(entries)
        assert all(len(m) == 9108 for _, _, m in entries)

        # Cohorts
        for c in PAPER_COHORTS:
            assert ("cohort", c) in by_key

        # 13 citation bins partition all 9,108 papers
        bin_sum = sum(sum(by_key[("citation_bin", b)]) for b in CITATION_BINS)
        assert bin_sum == 9108

        # Tail band matches LONG_TAIL_BINS
        n_le = sum(by_key[("tail_band", "<=32")])
        n_gt = sum(by_key[("tail_band", ">32")])
        assert n_le + n_gt == 9108
        assert n_le == sum(sum(by_key[("citation_bin", b)]) for b in LONG_TAIL_BINS)

        # Recognition groups match designdoc counts
        assert sum(by_key[("group", "recalled")]) == 214
        assert sum(by_key[("group", "known")]) == 5680
        assert sum(by_key[("group", "notsure")]) == 994
        assert sum(by_key[("group", "unknown")]) == 2220

        # Split v3 parts match designdoc counts
        assert sum(by_key[("part", "build")]) == 3446
        assert sum(by_key[("part", "tune")]) == 1833
        assert sum(by_key[("part", "test")]) == 3829


class TestPopQAStrataRealInputs:
    def test_strata_masks_counts(self, real_inputs):
        rows = load_popqa(real_inputs)
        cohorts = popqa_cohort_masks(rows)
        assert tuple(cohorts.keys()) == POPQA_COHORTS == ("all", "surface_author", "s_pop<100")
        assert sum(cohorts["all"]) == 14267
        assert sum(cohorts["surface_author"]) == 1514
        assert sum(cohorts["s_pop<100"]) == 1399

        entries = popqa_strata_masks(rows)
        by_key = {(g, v): m for g, v, m in entries}
        assert len(by_key) == len(entries)
        assert all(len(m) == 14267 for _, _, m in entries)

        # Subsets
        assert sum(by_key[("subset", "all")]) == 14267
        assert sum(by_key[("subset", "surface_author")]) == 1514
        assert sum(by_key[("subset", "non_author")]) == 12753

        # 16 relations partition all rows
        rel_entries = [(v, sum(m)) for g, v, m in entries if g == "relation"]
        assert len(rel_entries) == 16
        assert sum(c for _, c in rel_entries) == 14267
        assert [v for v, _ in rel_entries] == sorted(v for v, _ in rel_entries)

        # s_pop bands match designdoc Section 5.4
        expected_bands = {
            "0-9": 18,
            "10-99": 1381,
            "100-999": 5791,
            "1000-9999": 4259,
            "10000-99999": 2235,
            ">=100000": 583,
        }
        assert tuple(expected_bands.keys()) == POPQA_SPOP_BANDS
        for band, expected in expected_bands.items():
            assert sum(by_key[("s_pop_band", band)]) == expected

        # Long-tail bands
        assert sum(by_key[("long_tail", "s_pop<100")]) == 1399
        assert sum(by_key[("long_tail", "s_pop<30")]) == 92

        # Text uniqueness
        assert sum(by_key[("text_uniqueness", "unique_text")]) == 12187
        assert sum(by_key[("text_uniqueness", "repeated_text")]) == 2080

        # Quality strata
        assert sum(by_key[("quality", "short_alias_excluded")]) == 14267 - 1215
        assert sum(by_key[("quality", "question_echo")]) == 437
