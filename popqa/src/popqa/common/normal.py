"""The normal form of an answer (docs/designdoc.md, merge): two answers are one option when their normal forms are
equal, and a copied answer counts as occurring in its text when its normal form is found there as whole words. The
gold answers are never used here (the method stays free of the answer).

normal_form: Unicode NFKC, lower case, curly quotes and dashes folded; leading quotes and other non-letters removed; a
leading "the", "a" or "an" followed by a space and a word of two or more letters removed ("A. Lincoln", "A J
Quinnell" and "A. J. Quinnell" keep their initial, and the last two are one form); apostrophes removed and full stops removed unless between two digits ("D.C."
-> "dc", "O'Neill" -> "oneill", "3.5" stays "3.5"); "+" and "#" kept ("C++", "C#" and "C" stay apart); every other
character that is not a letter, a digit or white space made a space (commas, hyphens, quotes, emoji, symbols); white
space collapsed. Example:
'"The Beatles."' and 'the beatles' -> 'beatles'; "Washington, D.C." -> "washington dc"; "rock-and-roll" ->
"rock and roll"."""

from __future__ import annotations

import re
import unicodedata

ARTICLES = ("the", "a", "an")
ARTICLE = re.compile(r"^(?:the|a|an)\s+(?=\w\w)")         # not before an initial: "A J Quinnell" keeps its "a"
KEPT = "+#"
FOLD = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                      "−": "-", " ": " "})


def normal_form(text: str) -> str:
    """The answer's normal form (module docstring); "" for a text with no letter or digit."""
    t = unicodedata.normalize("NFKC", text).translate(FOLD).lower().strip()
    t = t.lstrip("".join(ch for ch in set(t) if not ch.isalnum()))      # leading quotes and the like
    t = ARTICLE.sub("", t) if len(t.split()) > 1 else t
    out = []
    for i, ch in enumerate(t):
        if ch == ".":
            keep = 0 < i < len(t) - 1 and t[i - 1].isdigit() and t[i + 1].isdigit()
            out.append("." if keep else "")
        elif ch == "'":
            out.append("")
        else:
            out.append(ch if (ch.isalnum() or ch.isspace() or ch in KEPT) else " ")
    return " ".join("".join(out).split())


def occurs_in(answer: str, text: str) -> bool:
    """True when the answer's normal form occurs in the text's as whole words ("iran" is not found in "iranian"; an
    article the text puts before it does not matter). An answer with no letter or digit occurs nowhere."""
    a = normal_form(answer)
    return bool(a) and f" {a} " in f" {normal_form('x ' + text)} "     # "x " keeps the text's own leading article
