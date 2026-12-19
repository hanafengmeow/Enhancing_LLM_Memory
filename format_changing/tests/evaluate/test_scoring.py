"""Tests for format_changing.evaluate.scoring (Paper and PopQA exact parity)."""

from __future__ import annotations

import pytest

from format_changing.common.inputs import load_papers, load_popqa
from format_changing.evaluate.scoring import (
    clean_golds,
    first_line,
    is_question_echo,
    is_refusal,
    is_short_alias,
    looks_like_title,
    main_correct,
    normal_form,
    score_paper_item,
    score_popqa_item,
)


class TestPaperScoring:
    def test_score_paper_item_primary_and_raw(self):
        gold = ["Simon Baker", "Takeo Kanade", "Wei Wang", "Bo Li"]
        res = score_paper_item(gold, "Simon Baker; Simon Baker; Alice Smith", "stop")
        assert res["extracted_answer"] == "Simon Baker; Simon Baker; Alice Smith"
        assert res["m"] == 1
        assert res["h"] == 1
        assert res["u"] == 3
        assert res["names"] == 2
        assert res["m_strict"] == 1
        assert res["coverage"] == pytest.approx(0.25)
        assert res["recall"] == pytest.approx(1 / 5)
        assert res["precision"] == pytest.approx(0.5)
        assert res["f1"] == pytest.approx(2 / 6)
        assert res["perfect"] == 0
        assert res["any"] == 1
        assert res["first_author"] == 1
        assert res["no_names"] == 0
        assert res["matched_indices"] == [0]
        # Raw panel does not deduplicate repeated "Simon Baker"
        assert res["m_raw"] == 1
        assert res["h_raw"] == 2
        assert res["u_raw"] == 3
        assert res["recall_raw"] == pytest.approx(1 / 6)
        assert res["any_raw"] == 1

    def test_score_paper_item_without_raw(self):
        res = score_paper_item(["Simon Baker"], "Simon Baker", "stop", include_raw=False)
        assert res["extracted_answer"] == "Simon Baker"
        assert res["m"] == 1
        assert res["perfect"] == 1
        assert res["matched_indices"] == [0]
        for key in ("m_raw", "h_raw", "u_raw", "recall_raw", "any_raw"):
            assert key not in res

    def test_score_paper_item_length_cut_drops_last_name(self):
        gold = ["Simon Baker", "Takeo Kanade", "Xiangnan He"]
        res = score_paper_item(gold, "Simon Baker; Takeo Kanade; Xiangnan H", "length")
        assert res["m"] == 2
        assert res["h"] == 0
        assert res["u"] == 1
        assert res["matched_indices"] == [0, 1]

    def test_score_paper_item_none_reply(self):
        res = score_paper_item(["Simon Baker"], "none", "stop")
        assert res["m"] == 0
        assert res["h"] == 0
        assert res["u"] == 1
        assert res["precision"] is None
        assert res["no_names"] == 1
        assert res["matched_indices"] == []

    def test_score_paper_item_duplicate_gold_indices(self):
        gold = ["Wei Wang", "Bo Li", "Wei Wang", "W. Wang"]
        res = score_paper_item(gold, "Wei Wang; W. Wang", "stop")
        assert res["m"] == 2
        assert res["matched_indices"] == [0, 2]

    def test_score_paper_item_on_real_greedy_paper(self, real_inputs):
        papers = load_papers(real_inputs)
        hit = next(p for p in papers if p["group"] == "recalled")
        res = score_paper_item(hit["gold"]["authors"], hit["greedy_text"], hit["greedy_finish"])
        assert res["m"] >= 1
        assert len(res["matched_indices"]) == res["m"]
        assert res["recall"] == pytest.approx(res["m"] / (res["m"] + res["h"] + res["u"]))


class TestPopQAScoringHelpers:
    def test_clean_golds_strips_cf_collapses_ws_and_dedups(self):
        golds = [
            "\u200bVienna\u200f",
            "  Vienna  ",
            "\u200b\u200c  ",
            "",
            "New\u00a0\u200d   York",
            "New York",
            "Wien",
        ]
        assert clean_golds(golds) == ["Vienna", "New York", "Wien"]

    def test_first_line_strips_leading_double_newline_at_most_once(self):
        assert first_line("\n\nHerman Melville\nsecond") == "Herman Melville"
        assert first_line("\n\n\n\nHerman Melville\nsecond") == ""
        assert first_line("\nHerman Melville") == ""
        assert first_line("Vienna\nAustria") == "Vienna"

    def test_main_correct_exact_case_rules(self):
        assert main_correct("He was born in Vienna, Austria.", ["Vienna", "Wien"]) is True
        assert main_correct("the answer is vienna", ["Vienna"]) is True
        assert main_correct("United states", ["united states"]) is True
        assert main_correct("the answer is new york", ["New York"]) is True
        assert main_correct("the answer is New york", ["New York"]) is True
        assert main_correct("the answer is new York", ["New York"]) is False
        assert main_correct("Viennese", ["Vienna"]) is False
        assert main_correct("Vienna's", ["Vienna"]) is True  # substring rule
        assert main_correct("Paris", ["Vienna"]) is False
        assert main_correct("wrong line\nVienna", ["Vienna"]) is False
        assert main_correct("\n\nVienna\nother", ["Vienna"]) is True
        assert main_correct("anything", ["\u200b  ", ""]) is False

    def test_normal_form_parity(self):
        assert normal_form('"The Beatles."') == "beatles"
        assert normal_form("the beatles") == "beatles"
        assert normal_form("the U.S.") == "us"
        assert normal_form("U.S.") == "us"
        assert normal_form("A. Lincoln") == "a lincoln"
        assert normal_form("A J Quinnell") == "a j quinnell"
        assert normal_form("A. J. Quinnell") == "a j quinnell"
        assert normal_form("The 7 Samurai") == "the 7 samurai"
        assert normal_form("Washington, D.C.") == "washington dc"
        assert normal_form("O’Neill") == "oneill"
        assert normal_form("3.5") == "3.5"
        assert normal_form("C++") == "c++"
        assert normal_form("C#") == "c#"
        assert normal_form("rock-and-roll") == "rock and roll"
        assert normal_form("...") == ""

    def test_looks_like_title_and_is_refusal(self):
        assert looks_like_title("Can't Tell Me Nothing") is True
        assert looks_like_title("Unable to Say Goodbye") is True
        assert looks_like_title("I Don't Know") is True
        assert looks_like_title("CANNOT DETERMINE") is True
        assert looks_like_title("I don't know.") is False
        assert looks_like_title("I cannot answer that question") is False

        # Titles containing refusal phrases must NOT be marked refusals
        assert is_refusal("Can't Tell Me Nothing") is False
        assert is_refusal("Unable to Say Goodbye") is False
        assert is_refusal("I Don't Know") is False
        assert is_refusal("CANNOT DETERMINE") is False
        assert is_refusal("NA") is False  # Namibia gold string

        # True refusals and empty markers
        assert is_refusal("") is True
        assert is_refusal("   ...  ") is True
        assert is_refusal("none") is True
        assert is_refusal("A: none") is True
        assert is_refusal("N/A") is True
        assert is_refusal("N.A.") is True
        assert is_refusal("Unknown") is True
        assert is_refusal("I don't know.") is True
        assert is_refusal("I’m not sure") is True
        assert is_refusal("Cannot determine the answer.") is True
        assert is_refusal("There is no widely known public figure named Paul Garnault.") is True
        assert is_refusal("What is X? A: I don't know") is True
        assert is_refusal("What is X? A: Paris") is False

    def test_short_alias_and_question_echo(self):
        assert is_short_alias(["NA", "Namibia"]) is True
        assert is_short_alias(["\u200bA\u200b"]) is True
        assert is_short_alias(["USA", "United States"]) is False
        assert is_short_alias(["\u200b  "]) is False

        q = "In what city was Valdemar III of Denmark born?"
        assert is_question_echo(q, ["Denmark", "Ribe"]) is True
        assert is_question_echo(q, ["Copenhagen"]) is False
        assert is_question_echo(q, ["\u200b"]) is False


class TestScorePopQAItem:
    def test_standard_item(self):
        row = {
            "question": "In what city was Albert Einstein born?",
            "possible_answers": ["Ulm", "Ulm, Germany"],
        }
        res = score_popqa_item(row, "Ulm\nExtra explanation", cell="json_raw_3")
        assert res == {
            "extracted_answer": "Ulm\nExtra explanation",
            "main_correct": 1,
            "pred_words": 1,
            "pred_chars": 3,
            "is_refusal": 0,
            "is_short_alias": 0,
            "is_question_echo": 0,
        }

    def test_diag_bibtex_dual_readouts_never_max_combined(self):
        # Case 1: person name written "Last, First" -> parsed matches, raw does not
        person_row = {
            "question": "Who is the author of Moby-Dick?",
            "possible_answers": ["Herman Melville"],
        }
        res1 = score_popqa_item(
            person_row,
            "Herman Melville",
            trimmed_text="Melville, Herman",
            cell="bib3",
            is_diag_bibtex=True,
        )
        assert res1["parsed_bibtex_names"] == "Herman Melville"
        assert res1["extracted_answer"] == "Herman Melville"
        assert res1["raw_bibtex_field"] == "Melville, Herman"
        assert res1["parsed_bibtex_correct"] == 1
        assert res1["raw_bibtex_correct"] == 0

        # Case 2: non-person answer with comma -> raw matches, parsed swaps pieces
        place_row = {
            "question": "What is the capital of the United States?",
            "possible_answers": ["Washington, D.C."],
        }
        res2 = score_popqa_item(
            place_row,
            "D.C. Washington",
            trimmed_text="Washington, D.C.",
            cell="bib3",
            is_diag_bibtex=True,
        )
        assert res2["parsed_bibtex_names"] == "D.C. Washington"
        assert res2["raw_bibtex_field"] == "Washington, D.C."
        assert res2["parsed_bibtex_correct"] == 0
        assert res2["raw_bibtex_correct"] == 1
        # main_correct is NOT max-combined with raw_bibtex_correct
        assert res2["main_correct"] == 0

    def test_real_popqa_quality_counts(self, real_inputs):
        rows = load_popqa(real_inputs)
        n_short = sum(is_short_alias(r["possible_answers"]) for r in rows)
        n_echo = sum(is_question_echo(r["question"], r["possible_answers"]) for r in rows)
        assert n_short == 1215
        assert n_echo == 437
