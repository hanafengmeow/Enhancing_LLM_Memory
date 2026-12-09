"""The format flags of a list of names (lists.results.FLAG_MEANING): what a name list rarely holds but a model may write,
such as a digit, a symbol, a name of one word. The lists step flags each list by its shown names and keeps a flagged list
out of the options (the user, 2026-12-01: flagged lists stay out of the dataset for now); the people step flags each
spelling of a non-shown member the same way and keeps a flagged spelling out (code review of 2026-12-09: the people
step took every member's spellings, and a member's "Takashi Kato, Jr" or "Shigeo Asano" with a dagger reached the
names question although the lists step keeps such names out).
"""

from __future__ import annotations

import unicodedata

from shared_core.authorship.questions.numbered import NAME_JOIN

PLAIN_PUNCTUATION = ".-'’,"                  # what a plain name list holds besides letters and spaces
ORDINALS = "ªº"                              # "M.ª Teresa": Spanish abbreviations, no other script


def flags_of(names: list[str], removed: bool) -> list[str]:
    """The format flags of an option with these shown names (results.FLAG_MEANING), in that table's order."""
    text = NAME_JOIN.join(names)
    letters = [ch for ch in text if ch.isalpha()]
    tokens = [[t.strip(PLAIN_PUNCTUATION) for t in n.split()] for n in names]
    found = {
        "one_token_name": any(len(n.split()) == 1 for n in names),
        "initials_only_name": any(t and all(len(x) == 1 and x.isalpha() for x in t) for t in tokens),
        "no_letter_name": any(not any(ch.isalpha() for ch in n) for n in names),
        "comma_in_name": any("," in n for n in names),
        "and_word": any(n.lower() == "and" or n.lower().startswith("and ") for n in names),
        "digit": any(unicodedata.category(ch).startswith("N") for ch in text),      # Nd, and "Ⅲ" (Nl), "³" (No)
        "symbol": any(not (ch.isalnum() or ch == " " or ch in PLAIN_PUNCTUATION) for ch in text),
        "non_latin": any("LATIN" not in unicodedata.name(ch, "") and ch not in ORDINALS for ch in letters),
        "invisible_removed": removed,
    }
    return [k for k, v in found.items() if v]
