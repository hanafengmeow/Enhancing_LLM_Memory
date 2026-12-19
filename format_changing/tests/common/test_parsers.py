"""Unit tests for format_changing.common.parsers."""

from __future__ import annotations

import pytest

from format_changing.common.parsers import (
    PARSE_STATUSES,
    bibtex_field,
    bibtex_field_text,
    extract_field,
    parse_bibtex_authors,
    parse_bibtex_authors_body,
    popqa_bibtex_readouts,
    strip_latex,
)


def test_parse_statuses_constant():
    assert PARSE_STATUSES == (
        "clean",
        "unclosed_eos",
        "truncated_recovered",
        "fallback_raw",
        "placeholder",
        "empty",
    )


def test_strip_latex_and_bibtex_parity():
    assert strip_latex(r"L{\'e}on") == "Leon"
    assert strip_latex(r"{\v{S}}ar{\'\i}k") == "Sarik"
    assert strip_latex(r"{\ss} {\aa} {\AA} {\ae} {\AE} {\oe} {\OE} {\o} {\O} {\l} {\L} {\i} {\j}") == (
        "ss a A ae AE oe OE o O l L i j"
    )
    assert strip_latex("Jean~Dupont") == "Jean Dupont"

    nested = r"L{\'e}on, A. and {Smith, Jr.}, B.}," + "\n  year = {2020}"
    field, found = bibtex_field(nested)
    assert found is True
    assert field == r"L{\'e}on, A. and {Smith, Jr.}, B."
    assert bibtex_field_text(nested) == field

    unclosed = "Baker, Simon and Kanade, Takeo"
    assert bibtex_field(unclosed) == (unclosed, False)
    assert bibtex_field_text(unclosed) == unclosed

    text = "He, Xiangnan and Chua, Tat-Seng and Last, Jr., First and others and Solo}"
    assert parse_bibtex_authors(text) == [
        "Xiangnan He",
        "Tat-Seng Chua",
        "First Last Jr.",
        "Solo",
    ]
    assert parse_bibtex_authors_body("Baker, Simon and Kanade, Takeo") == ["Simon Baker", "Takeo Kanade"]
    assert parse_bibtex_authors("A,  and B, , C}") == ["A", "C B"]


def test_worked_examples_from_designdoc():
    # Example 1: Clean JSON stopped by STOP["json"], plus escaped quotes inside string.
    val, status = extract_field("json", "Simon Baker; Takeo Kanade", "stop", '"\n}')
    assert (val, status) == ("Simon Baker; Takeo Kanade", "clean")
    val, status = extract_field("json", r'\"Moby-Dick\"', "stop", '"\n}')
    assert (val, status) == ('"Moby-Dick"', "clean")

    # Example 2: Unclosed JSON before EOS token.
    val, status = extract_field("json", "Simon Baker; Takeo Kanade", "stop", None)
    assert (val, status) == ("Simon Baker; Takeo Kanade", "unclosed_eos")

    # Example 3: Truncated JSON at max_new_tokens.
    val, status = extract_field("json", "Simon Baker; Takeo Kanade; Xiangnan H", "length", None)
    assert (val, status) == ("Simon Baker; Takeo Kanade; Xiangnan H", "truncated_recovered")

    # Example 4: 0-shot MediaWiki markup & BibTeX placeholder.
    val, status = extract_field("wiki_infobox", " [[Simon Baker]]; [[Takeo Kanade]]", "stop", "\n}}")
    assert (val, status) == ("Simon Baker; Takeo Kanade", "clean")
    val, status = extract_field("bib0", "<NAME> and <NAME>", "length", None)
    assert (val, status) == ("<NAME>; <NAME>", "placeholder")


def test_nl_and_chat_aliases():
    assert extract_field("nl", "Simon Baker\nextra", "stop", "\n", wrapper="raw") == ("Simon Baker", "clean")
    assert extract_field("nl", "Simon Baker\nextra", "stop", None, wrapper="chat") == ("Simon Baker\nextra", "clean")
    assert extract_field("chat0", "A; B\nC", "stop", None) == ("A; B\nC", "clean")
    assert extract_field("chat3", "A; B", "length", None) == ("A; B", "truncated_recovered")
    assert extract_field("nl", "   ", "stop", None, wrapper="chat") == ("", "empty")
    assert extract_field("nl", "<NAME>; Takeo", "length", None, wrapper="raw") == ("<NAME>; Takeo", "placeholder")


def test_kv_list3_and_list3_bibnames():
    assert extract_field("kv", "Simon Baker; Takeo Kanade\nTitle: x", "stop", "\n") == (
        "Simon Baker; Takeo Kanade",
        "clean",
    )
    assert extract_field("kv", "Authors: Simon Baker; Takeo Kanade", "stop", "\n") == (
        "Simon Baker; Takeo Kanade",
        "fallback_raw",
    )
    assert extract_field("kv", "answer: Herman Melville", "stop", "\n") == ("Herman Melville", "fallback_raw")
    assert extract_field("list3", "Simon Baker, Takeo Kanade.\n", "stop", "\n") == (
        "Simon Baker, Takeo Kanade",
        "clean",
    )
    assert extract_field("list3", "Authors: Mary Jones.", "stop", None) == ("Authors: Mary Jones", "clean")
    assert extract_field("list3", "Answer: Mary Jones.\nextra", "stop", "\n") == ("Answer: Mary Jones", "clean")
    # list3_bibnames parses BibTeX names without requiring a closing brace or stripping prefixes.
    assert extract_field("list3_bibnames", "Baker, Simon and Kanade, Takeo.\n", "stop", "\n") == (
        "Simon Baker; Takeo Kanade",
        "clean",
    )
    assert extract_field("list3_bibnames", "Baker, Simon and Kanade, Takeo", "length", None) == (
        "Simon Baker; Takeo Kanade",
        "truncated_recovered",
    )
    assert extract_field("list3_bibnames", "Authors: Baker, Simon and Kanade, Takeo.", "stop", None) == (
        "Simon Authors: Baker; Takeo Kanade",
        "clean",
    )
    assert extract_field("list3_bibnames", "Authors: Baker, Simon and <NAME>", "stop", "\n") == (
        "Simon Authors: Baker; <NAME>",
        "placeholder",
    )
    assert extract_field("kv", "Authors:   ", "stop", "\n") == ("", "empty")


def test_json_edge_cases():
    # Internal unescaped closing quote after trailing text.
    assert extract_field("json", 'Alice; Bob"\n}', "stop", None) == ("Alice; Bob", "clean")
    # Even backslashes before quote closes the string.
    assert extract_field("json", r'Alice\\"', "stop", None) == ("Alice\\", "clean")
    # Escapes: \/, \n, \t, \uXXXX, and surrogate pair.
    assert extract_field("json", r"A\/B\t\u00e9\uD83D\uDE00", "stop", '"\n}') == ("A/B\té\U0001f600", "clean")
    # Dangling incomplete escapes on truncated output are stripped cleanly (not fallback).
    assert extract_field("json", "Simon Baker\\", "length", None) == ("Simon Baker", "truncated_recovered")
    assert extract_field("json", r"Simon Baker\u00", "length", None) == ("Simon Baker", "truncated_recovered")
    assert extract_field("json", r"Simon Baker\u", "stop", None) == ("Simon Baker", "unclosed_eos")
    # Malformed escapes preserve text and mark fallback_raw.
    assert extract_field("json", r"Simon\qBaker", "stop", '"\n}') == (r"Simon\qBaker", "fallback_raw")
    assert extract_field("json", r"Simon\u12ZZ", "stop", '"\n}') == (r"Simon\u12ZZ", "fallback_raw")
    # 0-shot array fallback (complete and truncated).
    assert extract_field("json", ' ["Simon Baker", "Takeo Kanade"]', "stop", None) == (
        "Simon Baker; Takeo Kanade",
        "fallback_raw",
    )
    assert extract_field("json", '["Simon Baker", "Takeo', "length", None) == ("Simon Baker", "fallback_raw")
    assert extract_field("json", "[]", "stop", None) == ("", "empty")
    assert extract_field("json", "", "stop", '"\n}') == ("", "empty")


def test_json_lone_surrogates_utf8_safe():
    from format_changing.common.parsers import _extract_json_array, _sanitize_surrogates

    # Valid surrogate pair (lowercase hex) still decodes cleanly.
    val, status = extract_field("json", r"\ud83d\ude00", "stop", '"\n}')
    assert (val, status) == ("\U0001f600", "clean")
    val.encode("utf-8")

    # Single-string lone surrogates (escaped, paired high+high, and raw char) stay UTF-8 safe and fallback_raw.
    for raw, expected in (
        (r"\ud800", r"\ud800"),
        (r"\udc00", r"\udc00"),
        (r"A\ud800B", r"A\ud800B"),
        (r"\uD83D\uD800", r"\uD83D\uD800"),
        ("A\ud800B", r"A\ud800B"),
    ):
        val, status = extract_field("json", raw, "stop", '"\n}')
        assert (val, status) == (expected, "fallback_raw")
        val.encode("utf-8")

    # Array lone surrogates (complete raw_decode and truncated regex fallback) stay UTF-8 safe and fallback_raw.
    for raw, expected in (
        (r'["\ud800"]', r"\ud800"),
        (r'["Ann", "\ud800"]', r"Ann; \ud800"),
        (r'["Ann", "\ud800", "Bob', r"Ann; \ud800"),
        ('["Ann", "\ud800", "Bob', r"Ann; \ud800"),
    ):
        val, status = extract_field("json", raw, "stop", None)
        assert (val, status) == (expected, "fallback_raw")
        val.encode("utf-8")

    # _extract_json_array propagates had_fallback cleanly.
    assert _extract_json_array('["Ann", "Bob"]') == ("Ann; Bob", False)
    assert _extract_json_array(r'["\ud800"]') == (r"\ud800", True)
    assert _extract_json_array(r'["Ann", "\q"]') == (r"Ann; \q", True)
    assert _extract_json_array(r'["Ann", "\ud800", "Bob') == (r"Ann; \ud800", True)
    assert _sanitize_surrogates("ok") == ("ok", False)
    assert _sanitize_surrogates("x\ud800y\udc00z") == (r"x\ud800y\udc00z", True)


def test_md_table_edge_cases():
    assert extract_field("md_table", " Simon Baker; Takeo Kanade ", "stop", " |\n") == (
        "Simon Baker; Takeo Kanade",
        "clean",
    )
    # Escaped pipe inside value stays intact; split happens at first unescaped pipe.
    assert extract_field("md_table", r" A \| B | trailing", "stop", "\n") == ("A | B", "clean")
    # Only an escaped pipe and a newline stop (no "|") -> unclosed_eos.
    assert extract_field("md_table", r"A \| B", "stop", "\n") == ("A | B", "unclosed_eos")
    assert extract_field("md_table", "A", "length", None) == ("A", "truncated_recovered")
    # Double-pipe echo skips empty leading cell and marks fallback_raw.
    assert extract_field("md_table", "|  | Simon Baker | extra", "stop", "\n") == ("Simon Baker", "fallback_raw")
    assert extract_field("md_table", "| Simon Baker", "stop", "|\n") == ("Simon Baker", "fallback_raw")
    assert extract_field("md_table", "| |", "stop", "|\n") == ("", "empty")
    assert extract_field("md_table", "| <NAME> |", "stop", "|\n") == ("<NAME>", "placeholder")


def test_wiki_infobox_edge_cases():
    raw = " [[Target|'''Simon Baker''']]<br/>[[Takeo Kanade]]<BR>''Extra''\n| other = x"
    assert extract_field("wiki_infobox", raw, "stop", None, task="paper") == (
        "Simon Baker; Takeo Kanade; Extra",
        "clean",
    )
    assert extract_field("wiki_infobox", " [[Washington, D.C.]]<br>USA", "stop", "\n}}", task="popqa") == (
        "Washington, D.C., USA",
        "clean",
    )
    assert extract_field("wiki_infobox", "Herman Melville", "stop", None, task="popqa") == (
        "Herman Melville",
        "unclosed_eos",
    )
    assert extract_field("wiki_infobox", "Herman Melv", "length", None, task="popqa") == (
        "Herman Melv",
        "truncated_recovered",
    )
    assert extract_field("wiki_infobox", "  }}", "stop", None) == ("", "empty")
    assert extract_field("wiki_infobox", "<NAME>\n}}", "stop", None) == ("<NAME>", "placeholder")


def test_bibtex_variants_and_popqa_readouts():
    assert extract_field("bib3", "Baker, Simon and Kanade, Takeo", "stop", "},\n") == (
        "Simon Baker; Takeo Kanade",
        "clean",
    )
    assert extract_field("bib3chat", "Baker, Simon}", "stop", None) == ("Simon Baker", "clean")
    assert extract_field("bib3", "Baker, Simon", "stop", None) == ("Simon Baker", "unclosed_eos")
    assert extract_field("bib0", "Baker, Sim", "length", None) == ("Sim Baker", "truncated_recovered")
    assert extract_field("bib0", "others", "stop", "}\n") == ("", "empty")
    assert extract_field("bib0", "others and <NAME>", "stop", "}\n") == ("<NAME>", "placeholder")

    assert popqa_bibtex_readouts("Melville, Herman") == {
        "parsed_bibtex_names": "Herman Melville",
        "raw_bibtex_field": "Melville, Herman",
    }
    assert popqa_bibtex_readouts("Washington, D.C.") == {
        "parsed_bibtex_names": "D.C. Washington",
        "raw_bibtex_field": "Washington, D.C.",
    }


def test_unknown_format_raises():
    with pytest.raises(ValueError, match="unknown format"):
        extract_field("xml", "x", "stop", None)
