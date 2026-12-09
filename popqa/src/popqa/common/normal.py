"""The normal form of an answer (docs/designdoc.md, merge): two answers are one option when their normal forms are
equal, and a copied answer counts as occurring in its text when its normal form is found there as whole words. The
gold answers are never used here (the method stays free of the answer).

normal_form: Unicode NFKC, lower case, curly quotes and dashes folded; apostrophes and full stops removed ("D.C." ->
"dc", "O'Neill" -> "oneill"); every other character that is not a letter, a digit or white space made a space
(commas, hyphens, quotes, emoji, symbols); a leading "the", "a" or "an" removed; white space collapsed. Example:
'"The Beatles."' and 'the beatles' -> 'beatles'; "Washington, D.C." -> "washington dc"; "rock-and-roll" ->
"rock and roll"."""

from __future__ import annotations

import re
import unicodedata

ARTICLES = ("the", "a", "an")
FOLD = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                      "−": "-", " ": " "})


def normal_form(text: str) -> str:
    """The answer's normal form (module docstring); "" for a text with no letter or digit."""
    t = unicodedata.normalize("NFKC", text).translate(FOLD).lower()
    t = "".join("" if ch in "'." else ch if (ch.isalnum() or ch.isspace()) else " " for ch in t)
    words = t.split()
    if len(words) > 1 and words[0] in ARTICLES:
        words = words[1:]
    return " ".join(words)


def occurs_in(answer: str, text: str) -> bool:
    """True when the answer's normal form occurs in the text's as whole words ("iran" is not found in "iranian"; an
    article the text puts before it does not matter). An answer with no letter or digit occurs nowhere."""
    a = normal_form(answer)
    return bool(a) and f" {a} " in f" {normal_form('x ' + text)} "     # "x " keeps the text's own leading article
